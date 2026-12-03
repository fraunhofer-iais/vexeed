"""Strategy registries mapping config keys to strategy classes and their Specs."""

from __future__ import annotations

import importlib
import logging
import pkgutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema

from vexeed.utils.strict_model import StrictSpec

logger = logging.getLogger(__name__)

T = TypeVar("T")


class RegistryError(Exception):
    """Raised on invalid registry usage (e.g. duplicate keys, missing specs)."""

    pass


class RegistryKeyError(RegistryError, KeyError):
    """Raised when a key is not registered."""

    pass


class SpecUnion:
    """Pydantic-compatible annotation that resolves to a tagged union at schema-build time."""

    def __init__(self, registry: Registry) -> None:
        """Initialises the SpecUnion.

        Args:
            registry (Registry): Registry whose Spec classes form the union.
        """
        self._registry = registry

    def __get_pydantic_core_schema__(
        self, source_type: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        """Builds a tagged-union schema over all registered Specs, triggering discovery if empty."""
        spec_classes = self._get_spec_classes()

        # Lazy discovery: if THIS registry is empty, force (re-)discovery.
        if not spec_classes:
            logger.warning(
                "[%s] Registry empty at schema-build time. Triggering discovery...",
                self._registry.name,
            )
            from vexeed.discovery import discover_all

            # force=True: retry even if a prior call set _DISCOVERY_DONE
            discover_all(force=True, raise_on_error=False)

            spec_classes = self._get_spec_classes()

        if not spec_classes:
            raise RegistryError(
                f"[{self._registry.name}] No spec classes registered after discovery. "
                f"Ensure strategy modules under 'strategies/' use "
                f"`from registry import {self._registry.name}` and "
                f"`@{self._registry.name}.register(...)` decorators.\n"
                f"All registries: { {r.name: len(r._entries) for r in _ALL} }\n"
                f"If this persists, run the following to surface the real underlying "
                f"import error (discovery.py silently swallows plain ImportErrors):\n"
                f"    PYTHONPATH=src python -c "
                f'"import discovery; discovery.discover_all(raise_on_error=True, force=True)"'
            )

        if len(spec_classes) == 1:
            only_cls = next(iter(spec_classes.values()))
            return handler.generate_schema(only_cls)

        choices: dict[str, CoreSchema] = {}
        for key, spec_cls in spec_classes.items():
            choices[key] = handler.generate_schema(spec_cls)

        return core_schema.tagged_union_schema(
            choices=choices,
            discriminator=self._registry.discriminator,
        )

    def _get_spec_classes(self) -> dict[str, type]:
        """Returns the registered Spec classes keyed by registry key."""
        return {
            key: entry["spec_cls"]
            for key, entry in self._registry._entries.items()
            if entry["spec_cls"] is not None
        }

    def __repr__(self) -> str:
        return f"<SpecUnion:{self._registry.name}>"


class Registry:
    """Maps keys to strategy classes and builds instances from their Specs."""

    def __init__(
        self,
        name: str,
        discriminator: str = "style",
        *,
        cache_instances: bool = False,
        hash_excluded_fields: set[str] | None = None,
    ) -> None:
        """A strategy registry.

        Args:
            name: Registry name.
            discriminator: Spec attribute used to pick the concrete class.
            cache_instances: If True, ``create`` reuses an existing instance whenever an
                equivalent spec (see ``hash_excluded_fields``) was already built. This
                folds the old ``CoverageCreator`` behaviour directly into the registry.
            hash_excluded_fields: Spec fields that do NOT influence the built object and
                must be ignored when computing the caching hash (e.g. ``coverage_type``,
                ``alias``).
        """
        self.name = name
        self.discriminator = discriminator
        self._cache_instances = cache_instances
        self._hash_excluded_fields = hash_excluded_fields or set()
        self._entries: dict[str, dict[str, Any]] = {}
        self._instances: dict[str, Any] = {}
        self.union = SpecUnion(self)

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    @staticmethod
    def _is_same_class_via_alias(existing_cls: type, new_cls: type) -> bool:
        """Detects whether ``new_cls`` is really the *same* class as ``existing_cls``,
        just re-imported under a different fully-qualified module name.

        This happens when both the project root and its ``src/`` subdirectory end up
        on ``sys.path`` simultaneously (e.g. pytest's rootdir insertion combined with a
        ``conftest.py`` that also adds ``src/`` directly): the identical source file
        gets executed twice, once as e.g. ``strategies.coverage.k_multisection`` and
        once as ``src.strategies.coverage.k_multisection``. Both executions define a
        class with the same ``__qualname__`` and behaviour, so the second registration
        attempt should be treated as a harmless duplicate rather than a real conflict.

        Args:
            existing_cls: The class already registered under the key.
            new_cls: The class attempting to (re-)register under the same key.

        Returns:
            bool: True if both classes appear to be the same logical class imported
                via two different module aliases (e.g. one module path equals the
                other prefixed with ``"src."``, or one is a dotted suffix of the
                other).
        """
        if existing_cls.__qualname__ != new_cls.__qualname__:
            return False

        existing_mod = existing_cls.__module__
        new_mod = new_cls.__module__

        if existing_mod == new_mod:
            return True

        shorter, longer = sorted([existing_mod, new_mod], key=len)
        return longer == f"src.{shorter}" or longer.endswith(f".{shorter}")

    def register(self, key: str, allow_override: bool = False) -> Callable[[type[T]], type[T]]:
        """Class decorator registering a strategy (and its nested ``Spec``) under ``key``.

        Args:
            key (str): Registry key (value of the discriminator field).
            allow_override (bool): Whether an existing key may be overwritten.

        Returns:
            Callable[[type[T]], type[T]]: The registering decorator.
        """

        def decorator(cls: type[T]) -> type[T]:
            if key in self._entries and not allow_override:
                existing_cls = self._entries[key]["cls"]

                if self._is_same_class_via_alias(existing_cls, cls):
                    logger.debug(
                        "[%s] Key %r already registered to an equivalent class %s "
                        "(re-imported via a different module alias: %s vs %s). "
                        "Skipping re-registration.",
                        self.name,
                        key,
                        cls.__name__,
                        existing_cls.__module__,
                        cls.__module__,
                    )
                    return cls

                raise RegistryError(
                    f"[{self.name}] Key {key!r} already registered to {existing_cls.__name__}."
                )

            spec_cls = self._extract_spec(cls)
            self._entries[key] = {"cls": cls, "spec_cls": spec_cls}

            logger.debug(
                "[%s] Registered %r → %s (spec: %s)",
                self.name,
                key,
                cls.__name__,
                spec_cls.__name__ if spec_cls else "None",
            )
            return cls

        return decorator

    # ------------------------------------------------------------------
    # Retrieval & instantiation
    # ------------------------------------------------------------------

    def get(self, key: str) -> type:
        """Returns the class registered under ``key``."""
        return self._get_entry(key)["cls"]

    def get_spec_cls(self, key: str) -> type[StrictSpec] | None:
        """Returns the Spec class registered under ``key``, if any."""
        return self._get_entry(key)["spec_cls"]

    def create(self, spec: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiates the class selected by the spec's discriminator.

        Args:
            spec (Any): Validated Spec instance.
            *args (Any): Extra positional constructor arguments.
            **kwargs (Any): Extra keyword constructor arguments.

        Returns:
            Any: The (possibly cached) strategy instance.
        """
        key = getattr(spec, self.discriminator, None)
        if key is None:
            raise RegistryError(
                f"[{self.name}] Spec {type(spec).__name__!r} has no "
                f"attribute {self.discriminator!r}."
            )

        if self._cache_instances:
            return self._create_cached(key, spec, *args, **kwargs)

        cls = self.get(key)
        return cls(spec, *args, **kwargs)

    # ------------------------------------------------------------------
    # Cached creation
    # ------------------------------------------------------------------

    def _create_cached(self, key: str, spec: Any, *args: Any, **kwargs: Any) -> Any:
        """Create-or-reuse an instance and apply alias handling."""
        from vexeed.utils.custom_exceptions import ConfigurationError
        from vexeed.utils.helper import get_spec_hash

        if key not in self._entries:
            raise ConfigurationError(
                f"[{self.name}] '{key}' is not registered. Available: {self.keys()}"
            )

        spec_hash = get_spec_hash(spec.model_dump(exclude=self._hash_excluded_fields))

        if spec_hash in self._instances:
            obj = self._instances[spec_hash]
        else:
            cls = self.get(key)
            obj = cls(spec, *args, **kwargs)
            self._instances[spec_hash] = obj

        alias = getattr(spec, "alias", None)
        if alias is not None and hasattr(obj, "add_ff_alias"):
            obj.add_ff_alias(alias=alias, cov_type=getattr(spec, "coverage_type", None))

        return obj

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def keys(self) -> list[str]:
        """Returns the sorted registered keys."""
        return sorted(self._entries.keys())

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def __repr__(self) -> str:
        return f"<Registry:{self.name} ({len(self._entries)} entries): {self.keys()}>"

    def clear(self) -> None:
        """Removes all entries and cached instances."""
        self._entries.clear()
        self._instances.clear()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_entry(self, key: str) -> dict[str, Any]:
        """Returns the entry for ``key`` or raises ``RegistryKeyError``."""
        if key not in self._entries:
            raise RegistryKeyError(f"[{self.name}] Key {key!r} not found. Available: {self.keys()}")
        return self._entries[key]

    @staticmethod
    def _extract_spec(cls: type) -> type[StrictSpec] | None:
        """Returns the nested ``Spec`` class of ``cls`` if it is a StrictSpec."""
        nested = getattr(cls, "Spec", None)
        if nested is not None and isinstance(nested, type) and issubclass(nested, StrictSpec):
            return nested
        return None


# ---------------------------------------------------------------------------
# One registry per strategy category
# ---------------------------------------------------------------------------

fitness = Registry("fitness")
termination = Registry("termination")
coverage = Registry(
    "coverage",
    cache_instances=True,
    hash_excluded_fields={"coverage_type", "alias"},
)
seed_selection = Registry("seed_selection")
mutation = Registry("mutation", discriminator="type")
oracle = Registry("oracle")
initial_seed_selection = Registry("initial_seed_selection", discriminator="type")
embedding = Registry("embedding", discriminator="backend")
dimensionality_reduction = Registry("dimensionality_reduction", discriminator="type")
seed_population_builder = Registry("seed_population_builder", discriminator="modality")  # NEW


_ALL: tuple[Registry, ...] = (
    fitness,
    termination,
    coverage,
    seed_selection,
    mutation,
    oracle,
    initial_seed_selection,
    embedding,
    dimensionality_reduction,
    seed_population_builder,  # NEW
)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

_discovered: set[str] = set()


def discover(paths: list[str]) -> None:
    """Imports all modules under the given packages/directories so they self-register.

    Args:
        paths (list[str]): Dotted package names or filesystem directories.
    """
    for path in paths:
        if path in _discovered:
            continue
        _discovered.add(path)

        fs_path = Path(path)
        if fs_path.is_dir():
            _discover_directory(fs_path, fs_path.name)
        else:
            _discover_package(path)


def _discover_package(package_name: str) -> None:
    """Recursively imports all submodules of an importable package."""
    try:
        package = importlib.import_module(package_name)
    except ImportError as exc:
        logger.warning("Cannot import package %r: %s", package_name, exc)
        return

    if not hasattr(package, "__path__"):
        return

    for _, modname, _ in pkgutil.walk_packages(
        path=package.__path__,
        prefix=package.__name__ + ".",
        onerror=lambda name: logger.warning("Import error scanning %s", name),
    ):
        try:
            importlib.import_module(modname)
        except Exception as exc:
            logger.warning("Failed to import %r: %s", modname, exc)


def _discover_directory(dir_path: Path, prefix: str) -> None:
    """Recursively imports all ``.py`` files in a directory under the module ``prefix``."""
    parent_str = str(dir_path.parent)
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)

    if (dir_path / "__init__.py").exists():
        try:
            importlib.import_module(prefix)
        except Exception as exc:
            logger.warning("Failed to import package %s: %s", prefix, exc)
            return

    for item in sorted(dir_path.iterdir()):
        if item.is_file() and item.suffix == ".py" and item.name != "__init__.py":
            modname = f"{prefix}.{item.stem}"
            try:
                importlib.import_module(modname)
            except Exception as exc:
                logger.warning("Failed to import %r: %s", modname, exc)
        elif item.is_dir() and not item.name.startswith(("_", ".")):
            _discover_directory(item, f"{prefix}.{item.name}")
