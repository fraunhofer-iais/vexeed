"""In-container Flask REST service for model registration and artifact persistence."""

# Runs inside the model's Docker container: discovers and instantiates the
# user-defined model class from `model_under_test`, calls its `setup()` method
# with optional training datasets, and persists the trained model and its
# signature to a shared-memory temporary directory for the host to collect.
#
# All logging in this process goes to stdout/stderr, which the host
# (ContainerWrapper) captures wholesale into a model.log file uploaded to
# MLflow, regardless of level. Routine per-request access log lines (e.g.
# "POST /register ... 200 -") are downgraded from werkzeug's default INFO to
# DEBUG via _QuietWSGIRequestHandler below, so they don't drown out genuinely
# important messages (setup progress, metrics, errors, ...) in the live
# host-terminal echo of container logs - they are still fully captured in
# model.log either way.

from __future__ import annotations

import contextlib
import inspect
import json
import logging
import os
import pickle
import signal
import sys
import tempfile
import traceback
from typing import Any

import fsspec
import pyarrow as pa
from flask import Flask, jsonify, request
from werkzeug.serving import WSGIRequestHandler

with contextlib.suppress(Exception):
    import atexit

    import torch._dynamo.utils as _dynamo_utils

    atexit.unregister(_dynamo_utils.dump_compile_times)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Access-log lines from werkzeug's dev server are downgraded to DEBUG (see
# _QuietWSGIRequestHandler below). The root logger stays at INFO so other
# libraries keep their normal verbosity; we only raise this one logger's
# level so its DEBUG records still reach the handlers (which accept any
# level) instead of being filtered out.
logging.getLogger("werkzeug").setLevel(logging.DEBUG)


def get_model_instance():
    """Dynamically discovers the model class in ``model_under_test`` and instantiates it.

    Returns:
        An instance of the model class found in ``model_under_test``.

    Raises:
        RuntimeError: If no class is found, or if more than one class is found in
            ``model_under_test``.
    """
    import model_under_test

    # Find all classes defined in model_under_test (not imported from elsewhere)
    classes = [
        cls
        for name, cls in inspect.getmembers(model_under_test, inspect.isclass)
        if cls.__module__ == model_under_test.__name__
    ]

    if not classes:
        raise RuntimeError("No class found in model_under_test")

    if len(classes) > 1:
        raise RuntimeError(
            f"Multiple classes found in model_under_test: {[cls.__name__ for cls in classes]}"
        )

    # Instantiate and return
    ModelClass = classes[0]
    return ModelClass()


def _make_pickle_safe_for_any_gpu_setup(model_obj: Any) -> None:
    """Makes ``model_obj`` safe to pickle and later serve on ANY single-GPU (or CPU) topology.

    The trained module - and ``model_obj.device`` if present - is moved onto
    a single canonical device: ``cuda:0`` if a GPU is visible in this
    registration container, otherwise ``cpu``. This guarantees the pickled
    artifact only ever references GPU ordinal 0 (which exists in any
    container that has at least one GPU) or no GPU at all, so it loads
    correctly regardless of which single GPU the *serving* container later
    exposes.

    Args:
        model_obj (Any): The trained model instance about to be pickled.
            Mutated in place; nothing is returned.
    """
    try:
        import torch
    except ImportError:
        logger.debug("torch not importable; skipping GPU-topology normalisation.")
        return

    available = torch.cuda.device_count()
    canonical_device = torch.device("cuda:0" if available >= 1 else "cpu")
    logger.info(
        "Normalising model for GPU-topology independence: "
        "torch.cuda.device_count()=%d, canonical_device=%s",
        available,
        canonical_device,
    )

    for attr_name, attr_val in list(vars(model_obj).items()):
        if isinstance(attr_val, torch.nn.Module):
            try:
                attr_val.to(canonical_device)
                logger.info("Moved model.%s to %s.", attr_name, canonical_device)
            except Exception as exc:
                logger.warning(
                    "Could not move model.%s to %s: %s", attr_name, canonical_device, exc
                )

    if hasattr(model_obj, "device"):
        model_obj.device = canonical_device
        logger.info("Reset model.device to %s.", canonical_device)


def parse_params(params: dict) -> dict:
    """Parses query parameters from strings to their proper Python types.

    Handles booleans, integers, floats, and strings. Removes ``request_id``
    from the returned dictionary.

    Args:
        params (dict): Dictionary of query parameters, typically strings from
            the HTTP request.

    Returns:
        dict: Dictionary with properly typed values, excluding ``request_id``.
    """
    parsed = {}

    for key, value in params.items():
        # Skip request_id
        if key == "request_id":
            continue

        # If already not a string, keep as is
        if not isinstance(value, str):
            parsed[key] = value
            continue

        # Handle booleans (case-insensitive)
        lower_value = value.lower()
        if lower_value in ("true", "1", "yes"):
            parsed[key] = True
        elif lower_value in ("false", "0", "no", ""):
            parsed[key] = False
        else:
            # Try to parse as number
            try:
                # Try int first (no decimal point)
                if "." not in value and "e" not in lower_value:
                    parsed[key] = int(value)
                else:
                    parsed[key] = float(value)
            except ValueError:
                # Keep as string if not a number
                parsed[key] = value

    return parsed


# --------------------------------------------------------------------------- #
# Flask initialisation & graceful shutdown                                    #
# --------------------------------------------------------------------------- #

app = Flask(__name__)


def _sigterm_handler(_signo, _stack_frame) -> None:
    """Exits cleanly when Docker sends SIGTERM.

    Args:
        _signo: The signal number received.
        _stack_frame: The current stack frame at the time of the signal.
    """
    sys.exit(0)


signal.signal(signal.SIGTERM, _sigterm_handler)


# --------------------------------------------------------------------------- #
# Werkzeug access-log noise reduction                                         #
# --------------------------------------------------------------------------- #
class _QuietWSGIRequestHandler(WSGIRequestHandler):
    """Logs routine HTTP access lines (e.g. ``"POST /register ... 200 -"``) at DEBUG.

    Werkzeug's dev server normally logs every request at INFO level, which
    drowns out genuinely important application logs (setup progress,
    metrics, errors, ...) coming from this same container. Downgrading
    access lines to DEBUG keeps them out of the "important" stream that
    ``ContainerWrapper`` echoes live to the host terminal, while they are
    still written to this process's stdout and therefore still fully
    captured in the host's ``model.log`` file.
    """

    def log_request(self, code="-", size="-") -> None:
        """Logs a completed HTTP request at DEBUG instead of the werkzeug default INFO.

        Args:
            code: The HTTP status code of the response (or ``"-"`` if unknown).
            size: The response size in bytes (or ``"-"`` if unknown).
        """
        self.log("debug", '"%s" %s %s', self.requestline, code, size)


# --------------------------------------------------------------------------- #
# REST endpoint                                                               #
# --------------------------------------------------------------------------- #


@app.route("/register", methods=["POST"])
def register_endpoint():
    """Starts a model registration run.

    Reads optional dataset splits from a shared-memory Arrow file, instantiates
    the model from ``model_under_test``, calls ``setup`` to train or evaluate,
    normalises it for GPU-topology independence (see module docstring), and
    persists the resulting model artefacts to a temporary directory in
    ``/dev/shm``.

    Query Parameters:
        request_id (str): UUID identifying the optional Arrow input files
            (``/dev/shm/request-<uuid>-<dataset_type>.arrow``) and used to
            correlate the response.
        seed (int, optional): Random seed.
        average (str, optional): Averaging strategy for metrics.
        selection_score (str, optional): Score used for model selection.
        batch_size (int, optional): Batch size for evaluation.

    Returns:
        flask.Response: On success::

            {
                "status": "ok",
                "request_id": "<uuid>",
                "metrics": <dict | None>,
                "artifact_path": "<path>"
            }

        On failure ``{"error": <message>, "traceback": <str>,
        "container": "model"}`` with HTTP 500.
    """
    request_id = request.args.get("request_id")
    if not request_id:
        return jsonify({"error": "Missing request_id"}), 400

    additional_parameters = parse_params(request.args.to_dict())
    logger.info("register(): request_id=%s, params=%s", request_id, additional_parameters)

    try:
        # Initialize all datasets as None
        datasets: dict[str, dict[str, dict[str, list] | None]] = {
            "train_data": {"input": None, "labels": None},
            "validation_data": {"input": None, "labels": None},
            "test_data": {"input": None, "labels": None},
        }

        for dataset_type in ["train_data", "validation_data", "test_data"]:
            arrow_path = f"/dev/shm/request-{request_id}-{dataset_type}.arrow"
            if not os.path.exists(arrow_path):
                continue

            with fsspec.open(f"file://{arrow_path}", "rb") as source:
                reader = pa.RecordBatchFileReader(source)
                batches = [reader.get_record_batch(i) for i in range(reader.num_record_batches)]

            table = pa.Table.from_batches(batches)
            meta = table.schema.metadata or {}

            input_cols = json.loads(meta.get(b"input_cols", "[]"))
            label_cols = json.loads(meta.get(b"label_cols", "[]"))

            input_data = {
                col: table.column(col).to_pylist()
                for col in input_cols
                if col in table.column_names
            }
            labels_data = {
                col: table.column(col).to_pylist()
                for col in label_cols
                if col in table.column_names
            }

            datasets[dataset_type]["input"] = input_data if input_data else None
            datasets[dataset_type]["labels"] = labels_data if labels_data else None
            logger.info(
                "register(): loaded %s split (%d input col(s), %d label col(s)).",
                dataset_type,
                len(input_data),
                len(labels_data),
            )

        # Execute user registration routine
        model = get_model_instance()
        logger.info("register(): instantiated model class %s", type(model).__name__)

        # Call setup to initialize model and get metrics
        metrics = model.setup(datasets=datasets, params=additional_parameters)
        logger.info("register(): setup() completed. metrics=%s", metrics)

        # Get signature
        signature = model.get_signature()

        # Normalise for GPU-topology independence BEFORE pickling, so the
        # artifact loads and runs correctly on any single-GPU (or CPU-only)
        # setup, regardless of which GPU this registration container
        # happened to use.
        _make_pickle_safe_for_any_gpu_setup(model)

        #  Persist artifacts in shared memory
        art_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="artifacts-")
        model_file = os.path.join(art_dir, "model")
        with open(model_file, "wb") as f:
            pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
        sig_file = os.path.join(art_dir, "signature.pkl")
        with open(sig_file, "wb") as f:
            pickle.dump(signature, f, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info("register(): artifacts written to %s", art_dir)

        return jsonify(
            {
                "status": "ok",
                "request_id": request_id,
                "metrics": metrics,  # Will be None if evaluate=False
                "artifact_path": art_dir,
            }
        )

    except Exception as exc:
        tb_str = traceback.format_exc()
        error_msg = f"{type(exc).__name__}: {exc!s}"

        # Log to container's stderr for debugging
        print(f"[MODEL CONTAINER ERROR]\n{tb_str}", file=sys.stderr)
        logger.error("register(): failed with %s", error_msg)

        return jsonify({"error": error_msg, "traceback": tb_str, "container": "model"}), 500


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # request_handler=_QuietWSGIRequestHandler downgrades routine per-request
    # access logs to DEBUG (see class docstring above).
    app.run(
        host="0.0.0.0",
        port=6000,
        debug=False,
        use_reloader=False,
        request_handler=_QuietWSGIRequestHandler,
    )
