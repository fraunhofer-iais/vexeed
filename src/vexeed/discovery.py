"""
Strategy discovery.

Recursively imports every module under the built-in `strategies` package
(and any user custom_strategies under `custom_strategies/`) so that module-level @register
decorators execute and populate the registries in `registry.py`.

Design goals:
  * Single source of truth: always import `registry` (never re-create it).
  * Recursive: walk_packages descends into every subpackage.
  * Loud by default: import failures raise with a real traceback instead
    of producing silent "0 entries".
  * Idempotent: safe to call multiple times (module import is cached).
  * custom_strategies: user-defined strategies in `custom_strategies/` are loaded after
    built-in strategies.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import ModuleType

from vexeed import registry

logger = logging.getLogger(__name__)

# Built-in package(s) that ship with the project.
BUILTIN_PACKAGES: Sequence[str] = ("vexeed.strategies",)

# Folder name (relative to the project root) holding optional, drop-in
# extension packages. Set to None to disable extension discovery.
custom_strategies_DIRNAME: str | None = "custom_strategies"

# Guard so repeated calls don't re-walk everything needlessly.
_DISCOVERY_DONE = False


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _registry_snapshot() -> dict[str, int]:
    """Entry count per registry, keyed by registry name."""
    return {r.name: len(r._entries) for r in registry._ALL}


def _get_project_root() -> Path:
    """Resolves the project root from the location of this file.

    Layout: <root>/src/vexeed/discovery.py → root = parent.parent.parent
    """
    return Path(__file__).resolve().parent.parent.parent


def _import_package_tree(pkg_name: str, *, raise_on_error: bool) -> list[str]:
    """
    Import `pkg_name` and every module/subpackage beneath it, recursively.

    Returns the fully-qualified names of all modules imported.

    Note: catches ``Exception`` (not just ``ImportError``) while importing
    each discovered module/subpackage. A strategy module can fail for many
    reasons besides a missing dependency (e.g. a ``RegistryError`` from a
    duplicate key, a ``pydantic.ValidationError`` in a nested ``Spec``, a
    plain ``AttributeError``); treating only ``ImportError`` as recoverable
    previously let non-``ImportError`` failures crash discovery unconditionally
    while giving *no* signal at all when ``pkgutil`` simply never visited a
    module (e.g. an implicit namespace package it failed to recurse into).
    """
    imported: list[str] = []

    # 1) Import the top-level package.
    try:
        pkg: ModuleType = importlib.import_module(pkg_name)
    except Exception as exc:
        logger.error("Cannot import package %r: %s", pkg_name, exc)
        if raise_on_error:
            raise
        return imported

    # 2) A plain module (no __path__) cannot be walked; record and stop.
    pkg_path = getattr(pkg, "__path__", None)
    if pkg_path is None:
        logger.debug("%r is a module, not a package (no __path__).", pkg_name)
        return [pkg_name]

    imported.append(pkg_name)

    # 3) Recursively walk.
    def _onerror(name: str) -> None:
        logger.error("Failed to import %r during discovery.", name)
        if raise_on_error:
            raise

    visited: list[str] = []
    for mod_info in pkgutil.walk_packages(
        path=list(pkg_path),
        prefix=pkg.__name__ + ".",
        onerror=_onerror,
    ):
        visited.append(mod_info.name)
        try:
            importlib.import_module(mod_info.name)
            imported.append(mod_info.name)
            logger.debug("Discovered %s (pkg=%s)", mod_info.name, mod_info.ispkg)
        except Exception as exc:
            logger.error("Import error in %r: %s", mod_info.name, exc)
            if raise_on_error:
                raise

    logger.debug("pkgutil.walk_packages under %r visited: %s", pkg_name, visited)
    return imported


def _import_loose_modules(directory: Path, package_name: str) -> list[str]:
    """Import .py files directly inside a directory (not in sub-packages).

    These are modules like `custom_strategies/my_oracle.py` that sit at the top level
    without any subdirectory structure.

    Args:
        directory: The filesystem path to scan.
        package_name: The importable package prefix (e.g. "custom_strategies").

    Returns:
        List of fully-qualified module names imported.
    """
    imported: list[str] = []
    for py_file in sorted(directory.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        mod_name = f"{package_name}.{py_file.stem}"
        if mod_name in sys.modules:
            imported.append(mod_name)
            continue
        try:
            importlib.import_module(mod_name)
            imported.append(mod_name)
            logger.debug("Discovered loose module %s", mod_name)
        except Exception as exc:
            logger.error("Failed to import loose module %r: %s", mod_name, exc)
    return imported


def _find_and_import_custom_strategies(*, raise_on_error: bool) -> list[str]:
    """Discover and import all extension modules and packages.

    Handles three organizational patterns:
      1. Loose .py files directly in custom_strategies/
      2. Sub-packages (directories with __init__.py)
      3. Nested sub-packages at any depth

    Returns:
        List of fully-qualified module names imported.
    """
    if custom_strategies_DIRNAME is None:
        return []

    project_root = _get_project_root()
    ext_dir = project_root / custom_strategies_DIRNAME

    if not ext_dir.is_dir():
        logger.debug("No custom_strategies directory at %s", ext_dir)
        return []

    # Ensure the project root is in sys.path so `import custom_strategies` works
    root_str = str(project_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    # Ensure the custom_strategies package itself is importable
    try:
        importlib.import_module(custom_strategies_DIRNAME)
    except ImportError as exc:
        logger.error(
            "Cannot import custom_strategies package %r: %s. Ensure custom_strategies/__init__.py exists.",
            custom_strategies_DIRNAME,
            exc,
        )
        if raise_on_error:
            raise
        return []

    imported: list[str] = []

    # 1) Import loose .py files at the top level of custom_strategies/
    imported.extend(_import_loose_modules(ext_dir, custom_strategies_DIRNAME))

    # 2) Import sub-packages recursively
    for child in sorted(ext_dir.iterdir()):
        if child.is_dir() and not child.name.startswith(("_", ".")):
            if (child / "__init__.py").exists():
                pkg_name = f"{custom_strategies_DIRNAME}.{child.name}"
                imported.extend(_import_package_tree(pkg_name, raise_on_error=raise_on_error))
            else:
                # Directory without __init__.py — try importing loose files inside it
                # by treating it as a namespace or scanning directly
                logger.debug(
                    "Sub-directory %s has no __init__.py; scanning for loose .py files.",
                    child.name,
                )
                # Create a virtual package path for it
                _ensure_namespace_package(child, f"{custom_strategies_DIRNAME}.{child.name}")
                imported.extend(
                    _import_loose_modules(child, f"{custom_strategies_DIRNAME}.{child.name}")
                )

    return imported


def _ensure_namespace_package(directory: Path, package_name: str) -> None:
    """Register a directory without __init__.py as an implicit namespace package.

    This allows `import custom_strategies.subdir.module` to work even without __init__.py.
    """
    if package_name in sys.modules:
        return

    import types

    pkg = types.ModuleType(package_name)
    pkg.__path__ = [str(directory)]
    pkg.__package__ = package_name
    pkg.__file__ = None  # type: ignore
    sys.modules[package_name] = pkg


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def discover(
    packages: Iterable[str],
    *,
    raise_on_error: bool = True,
) -> list[str]:
    """
    Import every module under each of `packages` (recursively).

    Returns the list of fully-qualified module names imported.
    """
    imported: list[str] = []
    for pkg_name in packages:
        imported.extend(_import_package_tree(pkg_name, raise_on_error=raise_on_error))
    return imported


def discover_all(
    *,
    include_custom_strategies: bool = True,
    raise_on_error: bool = True,
    force: bool = False,
) -> list[str]:
    """
    Import all built-in (and optionally extension) strategy modules so the
    registries are fully populated.

    Args:
        include_custom_strategies: also walk packages under the custom_strategies dir.
        raise_on_error:     re-raise import failures (recommended in dev).
        force:              re-run even if discovery already completed.

    Returns:
        The fully-qualified names of every module imported.

    Raises:
        RuntimeError: if discovery imported modules but registered 0 entries
            in one or more registries, or overall registered nothing at all.
            The error message lists exactly which modules were actually
            imported, so a strategy module that ``pkgutil`` silently failed
            to visit (e.g. due to a missing ``__init__.py`` on an implicit
            namespace package) is immediately visible by its absence from
            that list.
    """
    global _DISCOVERY_DONE
    if _DISCOVERY_DONE and not force:
        logger.debug("discover_all() already ran; skipping (use force=True).")
        return []

    before = _registry_snapshot()

    # 1) Discover built-in strategies
    imported = discover(BUILTIN_PACKAGES, raise_on_error=raise_on_error)

    # 2) Discover user custom_strategies
    if include_custom_strategies:
        ext_imported = _find_and_import_custom_strategies(raise_on_error=raise_on_error)
        imported.extend(ext_imported)
        if ext_imported:
            logger.info("Loaded %d extension module(s).", len(ext_imported))

    after = _registry_snapshot()
    for name in sorted(after):
        if after[name] != before.get(name, 0):
            logger.info("registry %-22s %d -> %d", name, before.get(name, 0), after[name])

    total = sum(after.values())
    if total == 0:
        raise RuntimeError(
            f"discover_all() imported {len(imported)} module(s) but registered 0 entries.\n"
            "Checklist:\n"
            "  1. Every subfolder under the strategy packages has __init__.py.\n"
            "  2. Strategy files use the SAME registry import "
            "(`from registry import coverage`, etc.).\n"
            "  3. The registry module is imported by exactly one path "
            "(no duplicate 'registry' vs 'src.registry').\n"
            f"Imported modules: {imported}"
        )

    empty_after = [name for name, count in after.items() if count == 0]
    if empty_after:
        raise RuntimeError(
            f"discover_all() finished but the following registries have 0 entries: "
            f"{empty_after}.\n"
            f"Modules actually imported ({len(imported)} total): {sorted(imported)}\n"
            "If the module defining the missing strategy is NOT in that list, "
            "pkgutil never visited it (common cause: a missing __init__.py on an "
            "implicit namespace package under 'strategies/', which can make "
            "pkgutil.walk_packages silently skip it instead of raising). "
            "If it IS in that list, the module imported successfully but its "
            "@registry.<name>.register(...) decorator never ran or targeted a "
            "different registry instance - check for duplicate 'registry' module "
            "imports (e.g. 'registry' vs 'src.registry')."
        )

    _DISCOVERY_DONE = True
    logger.info("Discovery complete: %d modules, %d registry entries.", len(imported), total)
    return imported


if __name__ == "__main__":
    # Standalone diagnostic run: python discovery.py
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(levelname)-7s %(name)s: %(message)s",
    )
    mods = discover_all(raise_on_error=True, force=True)
    print(f"\nImported {len(mods)} modules.")
    for r in registry._ALL:
        print(f"  {r.name:<22} {len(r._entries)} entries -> {list(r._entries)}")
