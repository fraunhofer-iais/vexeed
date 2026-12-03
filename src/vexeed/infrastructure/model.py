"""ML model lifecycle management for containerized MLflow deployments."""

from __future__ import annotations

import logging
import os
import pickle
import re
import shutil
import tarfile
from copy import deepcopy
from typing import Any

import mlflow
from mlflow.models.utils import PyFuncInput
from pydantic import Field, field_validator, model_validator

from vexeed.infrastructure.container import ContainerWrapper
from vexeed.store.sql.metadata import ModelMD
from vexeed.utils.deps import detect_dependencies
from vexeed.utils.env_reader import config
from vexeed.utils.helper import (
    PATTERNS,
    get_file_hash,
    is_valid_domain,
    is_valid_prefix,
    is_valid_tag,
    set_default_uuid,
    uuid,
)
from vexeed.utils.strict_model import StrictSpec

# The module path MLflow should use to import the loader.
# Since src/ is on sys.path, "infrastructure.model" resolves to this file.
LOADER_MODULE = "vexeed.infrastructure.model"


class DependencySpec(StrictSpec):
    """Specifies external and local dependencies required by a model."""

    external: list[str] | None = Field(
        default=None,
        description=(
            "List of external Python packages required by the model "
            "(e.g., ['torch', 'transformers'])."
        ),
    )
    local: list[str] | None = Field(
        default=None,
        description=(
            "List of local source files or modules required by the model "
            "(e.g., ['./src/utils.py'])."
        ),
    )

    @field_validator("external", "local")
    @classmethod
    def validate_non_empty_strings(cls, value: list[str] | None) -> list[str] | None:
        """Ensures dependency lists, if given, are non-empty and contain non-empty strings."""
        if value is not None:
            if len(value) == 0:
                raise ValueError("Dependency list cannot be empty.")
            if not all(isinstance(item, str) and len(item) > 0 for item in value):
                raise ValueError("All dependencies must be non-empty strings.")
        return value


class Model:
    """
    Model abstraction used for registration, loading, prediction, and artifact handling.

    MLmodel files reference a loader_module. Old archives use "model", new archives
    use "infrastructure.model". The setup() method patches old references automatically.
    """

    filename = "model.tar.zst"

    class Spec(StrictSpec):
        """
        Single spec describing a model, used both for referencing/loading an existing
        model and for registering a new one.

        Mode is inferred from ``module``:
          * ``module is None`` -> reference mode. ``name`` may include a domain/prefix,
            an optional ``:tag`` or an ``@hash``; fields are normalized via
            ``set_default_uuid``.
          * ``module`` set     -> registration mode. ``name`` may include a domain/prefix
            and an optional ``:tag`` only (a hash is not allowed), and ``module`` must
            point to an existing file.
        """

        name: str = Field(
            description=(
                "Path to the model within the store. May include domain, prefix, tag, or hash."
            )
        )
        module: str | None = Field(
            default=None,
            description=(
                "Path to the Python module file that implements the model's "
                "registration/prediction interface. When set, the spec is treated as "
                "a registration spec."
            ),
        )
        domain: str | None = Field(
            default=None,
            description="Domain namespace of the model.",
        )
        prefix: str | None = Field(
            default=None,
            description="Optional path prefix used to organize models within a domain.",
        )
        hash: str | None = Field(
            default=None,
            description="SHA256 hash identifying the exact model version (reference only).",
        )
        tag: str | None = Field(
            default=None,
            description="Optional version tag.",
        )
        dependencies: DependencySpec | None = Field(
            default=None,
            description="Optional explicit dependencies for registration.",
        )
        prediction_parameters: dict[str, Any] = Field(
            default_factory=dict,
            description="Additional model-specific prediction parameters.",
        )

        @model_validator(mode="before")
        @classmethod
        def parse_name_and_set_defaults(cls, data: Any) -> Any:
            """In reference mode, normalize UUID fields from the combined name string."""
            if isinstance(data, dict):
                normalized = dict(data)
                # Registration parsing is handled in the after-validator below.
                if not normalized.get("module"):
                    set_default_uuid(normalized)
                return normalized
            return data

        @field_validator("name")
        @classmethod
        def validate_name(cls, value: str) -> str:
            """Ensures the model name is a non-empty string."""
            if not isinstance(value, str) or len(value) == 0:
                raise ValueError("Model name must not be empty.")
            return value

        @field_validator("domain")
        @classmethod
        def validate_domain(cls, value: str | None) -> str | None:
            """Ensures the domain, if given, is valid."""
            if value is not None and not is_valid_domain(value):
                raise ValueError(f"Invalid model domain: {value}")
            return value

        @field_validator("prefix")
        @classmethod
        def validate_prefix(cls, value: str | None) -> str | None:
            """Ensures the prefix, if given, is valid."""
            if value is not None and not is_valid_prefix(value):
                raise ValueError(f"Invalid model prefix: {value}")
            return value

        @field_validator("hash")
        @classmethod
        def validate_hash(cls, value: str | None) -> str | None:
            """Ensures the hash, if given, is a SHA256 digest."""
            if value is not None and re.match(r"^(sha256:)?[0-9a-f]{64}$", value) is None:
                raise ValueError("Invalid hash format. Must be a valid SHA256 digest.")
            return value

        @field_validator("tag")
        @classmethod
        def validate_tag(cls, value: str | None) -> str | None:
            """Ensures the tag, if given, is valid."""
            if value is not None and not is_valid_tag(value):
                raise ValueError(f"Invalid model tag: {value}")
            return value

        @model_validator(mode="after")
        def finalize(self) -> Model.Spec:
            """Apply mode-specific normalization/validation."""
            default_domain = config.get("DOMAIN", config.get("DEFAULT_DOMAIN", "localhost"))

            # ----- reference mode -----
            if self.module is None:
                if self.domain is None:
                    self.domain = default_domain
                return self

            # ----- registration mode -----
            rgx = (
                f"^(({PATTERNS['domain']}/)?({PATTERNS['prefix']})/)?"
                f"({PATTERNS['name']})"
                f"(:{PATTERNS['tag']}|@{PATTERNS['hash']})?$"
            )

            mtc = re.match(rgx, self.name)
            if mtc is None:
                raise ValueError(f"Invalid object name '{self.name}'.")

            final_name = mtc.group(4)
            derived_domain = mtc.group(2)[:-1] if mtc.group(2) is not None else None
            derived_prefix = mtc.group(3) if mtc.group(3) is not None else None

            if mtc.group(5) is not None:
                if mtc.group(5).startswith("@"):
                    raise ValueError(
                        f"The name '{self.name}' contains a hash value, which is not allowed "
                        "for registering models."
                    )
                derived_tag = mtc.group(5)[1:]
            else:
                derived_tag = None

            if self.prefix and derived_prefix and self.prefix != derived_prefix:
                raise ValueError(
                    f"Specified prefix '{self.prefix}' does not match derived prefix "
                    f"'{derived_prefix}'."
                )
            self.prefix = derived_prefix or ""

            if self.domain and derived_domain and self.domain != derived_domain:
                raise ValueError(
                    f"Specified domain '{self.domain}' does not match derived domain "
                    f"'{derived_domain}'."
                )
            self.domain = derived_domain or default_domain

            if self.tag and derived_tag and self.tag != derived_tag:
                raise ValueError(
                    f"Specified tag '{self.tag}' does not match derived tag '{derived_tag}'."
                )
            self.tag = derived_tag or None

            if self.prefix:
                self.name = f"{self.prefix}/{final_name}"
            else:
                self.name = final_name

            if not os.path.exists(self.module):
                raise ValueError(f"Model module does not exist: {self.module}")

            return self

    # ─────────────────────────────────────────────────────────────────────────
    # Instance methods
    # ─────────────────────────────────────────────────────────────────────────

    def __init__(self, spec: Model.Spec) -> None:
        """Initialises the Model and resolves module dependencies in registration mode.

        Args:
            spec (Model.Spec): Model specification (reference or registration mode).
        """
        self.logger = logging.getLogger(__name__)
        self._metadata = ModelMD(**uuid(spec))
        self._module: dict[str, Any] = {}
        self._pyfunc = None

        # Reference mode: nothing to build, only metadata is needed.
        if spec.module is None:
            return

        module_path = os.path.abspath(spec.module)
        module_name, _ = os.path.splitext(os.path.basename(module_path))

        self._module = {
            "name": module_name,
            "path": module_path,
        }

        if spec.dependencies:
            self._module["external"] = (
                spec.dependencies.external if spec.dependencies.external else []
            )
            self._module["local"] = [module_path]

            if spec.dependencies.local:
                for local_dep in spec.dependencies.local:
                    if not os.path.isabs(local_dep):
                        local_dep = os.path.abspath(local_dep)

                    if os.path.exists(local_dep):
                        self._module["local"].append(local_dep)
                        self.logger.info("Added local dependency: %s", local_dep)
                    else:
                        self.logger.warning("Local dependency not found: %s", local_dep)
        else:
            self._module.update(**detect_dependencies(spec.module))

        self._module.setdefault("external", [])
        self._module.setdefault("local", [module_path])

        # add pandas to the list of external dependencies (if it's not already included):
        for required_package in ["pandas"]:
            if not any(str(dep).startswith(required_package) for dep in self._module["external"]):
                self._module["external"].append(required_package)

        self._module["external"] = sorted(set(self._module["external"]))

    def __del__(self) -> None:
        """Cleans up resources and unloads the model when the instance is destroyed."""
        try:
            self.unload()
        except Exception:
            pass

    @property
    def image_uuid(self) -> dict[str, str]:
        """The unique identifier of the container image associated with the deployed model."""
        return self._metadata.image_uuid

    @image_uuid.setter
    def image_uuid(self, val: dict[str, str]):
        """Sets the unique identifier of the container image used to deploy the model."""
        self._metadata.image_uuid = val

    @property
    def metadata(self) -> ModelMD:
        """The model's metadata record."""
        return self._metadata

    @metadata.setter
    def metadata(self, value: ModelMD) -> None:
        self._metadata = value

    @property
    def uuid(self) -> dict[str, Any]:
        """Return a deep copy so callers can safely pop keys without mutating internals."""
        return deepcopy(self._metadata.uuid)

    @property
    def tag(self) -> str | None:
        """The model tag."""
        return self._metadata.tag

    @property
    def externals(self) -> list[str]:
        """The external Python packages required by the model."""
        return list(self._module.get("external", []))

    @property
    def module_name(self) -> str:
        """The name of the Python module that contains the model class."""
        return self._module.get("name", "")

    @staticmethod
    def _patch_loader_module(mlmodel_path: str) -> None:
        """
        Patch the MLmodel file to use the new loader module path.

        Old archives have ``loader_module: model`` which no longer exists at the
        project root. This rewrites it to ``loader_module: infrastructure.model``
        so MLflow resolves the import correctly via sys.path (src/ is on sys.path).

        If the MLmodel already references ``infrastructure.model``, no change is made.

        Args:
            mlmodel_path: Path to the MLmodel file to patch.
        """
        with open(mlmodel_path, "r", encoding="utf8") as f:
            content = f.read()

        # Replace old loader_module reference with new path.
        # Match "loader_module: model" but NOT "loader_module: infrastructure.model"
        # or any other multi-part module name.
        patched = re.sub(
            r"(loader_module:\s*)model(\s*$|\s*\n)",
            rf"\g<1>{LOADER_MODULE}\2",
            content,
            flags=re.MULTILINE,
        )

        if patched != content:
            with open(mlmodel_path, "w", encoding="utf8") as f:
                f.write(patched)

    def setup(self, model_dir: str, debug: bool = False) -> None:
        """
        Load the model from the specified directory via MLflow pyfunc.

        Handles both old archives (loader_module: model) and new archives
        (loader_module: infrastructure.model) by patching the MLmodel file
        before loading.

        Args:
            model_dir: Directory containing the extracted model archive.
            debug: Whether to enable debug mode.
        """
        self.unload()

        mlmodel_path = os.path.join(model_dir, "MLmodel")
        data_dir = os.path.join(model_dir, "data")

        # Some stored artifacts contain an additional top-level "model/" directory.
        nested_model_dir = os.path.join(model_dir, "model")
        nested_mlmodel_path = os.path.join(nested_model_dir, "MLmodel")

        if not os.path.isfile(mlmodel_path) and os.path.isfile(nested_mlmodel_path):
            model_dir = nested_model_dir
            mlmodel_path = os.path.join(model_dir, "MLmodel")
            data_dir = os.path.join(model_dir, "data")

        if not os.path.isfile(mlmodel_path):
            raise FileNotFoundError(f"Missing MLmodel file: {mlmodel_path}")

        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"Missing data directory: {data_dir}")

        # Patch the loader_module from old "model" to "infrastructure.model"
        # so MLflow resolves it correctly without needing a root-level model.py.
        self._patch_loader_module(mlmodel_path)

        # Append debug flag
        with open(mlmodel_path, "a", encoding="utf8") as fh:
            fh.write(f"    debug: {debug}\n")

        # Load via MLflow — importlib.import_module("infrastructure.model") finds
        # this file directly since src/ is already on sys.path.
        self._pyfunc = mlflow.pyfunc.load_model(model_dir, suppress_warnings=True)

        try:
            self.image_uuid = self._pyfunc._model_impl.image_uuid
        except AttributeError:
            self.logger.warning("Loaded model implementation has no image_uuid attribute.")

        signature_path = os.path.join(model_dir, "data", "signature")

        if os.path.exists(signature_path):
            try:
                with open(signature_path, "rb") as f:
                    signature = pickle.load(f)
                self._pyfunc._model_meta.signature = signature
                self.logger.info("Attached custom signature from %s", signature_path)
            except Exception as e:
                self.logger.warning("Failed to load signature file %s: %s", signature_path, e)
        else:
            self.logger.warning("No signature found; params may be ignored.")

    def predict(self, data_input: PyFuncInput, params: dict):  # type: ignore[valid-type]
        """Generate predictions using the loaded model.

        Args:
            data_input: The input data for prediction.
            params: Additional parameters passed to the model.

        Returns:
            The predictions generated by the model.

        Raises:
            RuntimeError: If no model has been loaded.
        """
        if self._pyfunc is None:
            raise RuntimeError("No model has been loaded.")
        data_input = self._wrap_scalars_for_named_schema(data_input)
        return self._pyfunc.predict(data=data_input, params=params)

    def ensure_ready(self) -> None:
        """Ensures the underlying model service (e.g. the container) is ready.

        Useful for callers that want to emit a "starting work" log message
        only after confirming the backend can actually accept requests,
        rather than before, which would otherwise flip the natural ordering
        of "starting X" vs. "service ready" log lines.

        Raises:
            RuntimeError: If no model has been loaded.
        """
        if self._pyfunc is None:
            raise RuntimeError("No model has been loaded.")
        model_impl = getattr(self._pyfunc, "_model_impl", None)
        ensure_fn = getattr(model_impl, "_ensure_service_ready", None)
        if callable(ensure_fn):
            ensure_fn()

    def _wrap_scalars_for_named_schema(self, data_input: PyFuncInput) -> PyFuncInput:  # type: ignore[valid-type]
        """Wraps a bare list/tuple of scalars into named row-dicts if required.

        MLflow's schema enforcement converts a plain list of scalars (e.g.
        List[str]) into an unnamed pandas Series/DataFrame, which defaults to
        the integer column label 0. If the loaded model's signature declares
        a single NAMED input column (e.g. "value"), that mismatch causes
        MLflow to reject the input with "Model is missing inputs [...]."
        before it ever reaches the container.

        This wraps each scalar into ``{<column_name>: scalar}`` so the shape
        matches the declared signature, regardless of which call site
        produced the bare list.

        Args:
            data_input: The raw prediction input.

        Returns:
            PyFuncInput: The original input, or a list of single-key row
                dicts if wrapping was necessary and possible.
        """
        if not isinstance(data_input, (list, tuple)) or len(data_input) == 0:
            return data_input

        # Already row-shaped (e.g. Resource.to_model_input() output) - leave as-is.
        if isinstance(data_input[0], dict):
            return data_input

        try:
            cols = self._pyfunc._model_meta.signature.inputs.inputs  # type: ignore[union-attr]
        except AttributeError:
            return data_input

        if cols and len(cols) == 1:
            col_name = getattr(cols[0], "name", None)
            if col_name:
                return [{col_name: v} for v in data_input]

        return data_input

    def unload(self) -> None:
        """Unload the currently loaded pyfunc model."""
        if self._pyfunc is not None:
            try:
                self._pyfunc._model_impl.unload()
            except AttributeError:
                pass
            self._pyfunc = None

    def copy_sources_to(self, dest_dir: str) -> None:
        """
        Copy the local source dependencies of the model to the destination directory.

        The main module is renamed to model_under_test.py (matching old behavior).
        All other files keep their original names.

        Args:
            dest_dir: The destination folder path where source files will be copied.
        """
        if not self._module:
            return

        os.makedirs(dest_dir, exist_ok=True)
        module_dir = os.path.dirname(self._module.get("path", ""))

        for src in self._module.get("local", []):
            src = os.path.abspath(src)

            if not os.path.exists(src):
                self.logger.warning("Local source does not exist, skipping: %s", src)
                continue

            if os.path.isdir(src):
                dst = src.replace(module_dir, dest_dir)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                dst = src.replace(module_dir, dest_dir)
                os.makedirs(os.path.dirname(dst), exist_ok=True)

                # Rename the main module to model_under_test.py (old convention)
                module_name = self._module.get("name", "")
                if module_name and src.endswith(module_name + ".py"):
                    dst = os.path.join(os.path.dirname(dst), "model_under_test.py")
                else:
                    dst = os.path.join(os.path.dirname(dst), os.path.basename(src))

                shutil.copy(src, dst)
                self.logger.debug("Copied %s to %s", src, dst)

    def collect_results(self, model_dir: str, artifacts_path: str) -> None:
        """
        Collect model artifacts and package them into a single archive.

        Creates a deterministic tar archive with normalized metadata for
        reproducible hashes, then renames it to its SHA-256 hash.

        Archive layout:
            model.tar
            ├── .                    # full model_dir tree
            ├── ./data/model         # MLflow model blob from artifacts_path
            └── ./data/signature     # pickled ModelSignature (optional)

        Args:
            model_dir: Directory containing the model files to archive.
            artifacts_path: Path to the MLflow artifacts directory (included
                in the archive and removed afterwards).
        """
        filename = "model.tar"

        def reset_user(info: tarfile.TarInfo):
            """Filter to reset user/group info for reproducible archives."""
            if info.name.endswith(filename):
                return None
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            return info

        filepath = os.path.join(model_dir, filename)

        try:
            with tarfile.open(filepath, mode="w|") as tar:
                tar.add(model_dir, arcname=".", filter=reset_user)
                model_blob = os.path.join(artifacts_path, "model")
                sig_blob = os.path.join(artifacts_path, "signature.pkl")

                tar.add(model_blob, arcname=os.path.join(".", "data", "model"), filter=reset_user)
                tar.add(sig_blob, arcname=os.path.join(".", "data", "signature"), filter=reset_user)

            self._metadata.hash = get_file_hash(filepath)
            self._metadata.uri = "file://" + os.path.join(model_dir, self._metadata.hash)
            shutil.move(filepath, self._metadata.uri[7:])

        finally:
            shutil.rmtree(artifacts_path)

    def store(self, target_dir: str) -> str:
        """Store the model directory as a compressed tar artifact.

        Returns:
            Path to the created artifact.
        """
        os.makedirs(target_dir, exist_ok=True)
        archive_path = os.path.join(target_dir, self.filename)
        with tarfile.open(archive_path, "w") as tar:
            tar.add(target_dir, arcname=".")
        return archive_path

    def hash_artifact(self, path: str) -> str:
        """Compute the SHA-256 hash of a file."""
        return get_file_hash(path)


def _load_pyfunc(model_dir: str) -> ContainerWrapper:
    """
    MLflow pyfunc loader entry point.

    Called by MLflow after resolving:
        loader_module: infrastructure.model

    Args:
        model_dir: Directory containing the model artifacts.

    Returns:
        ContainerWrapper instance initialised with the model.
    """
    return ContainerWrapper(model_dir)
