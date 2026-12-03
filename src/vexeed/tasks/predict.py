"""
Flask-based model-serving entrypoint that runs inside the model container.

This module loads a pickled model artifact and exposes /predict and
/tokenize endpoints so the host (ContainerWrapper) can drive inference over
Arrow-backed shared memory.

## Loading a model artifact on any GPU setup

Artifacts produced by the current ``register.py`` are already normalised to
be GPU-topology independent (pinned to a single canonical device - see
``tasks/register.py``). This module additionally guards the unpickling step
itself: if the artifact still references a CUDA device that is unavailable
in *this* container (e.g. no GPU present here at all, or the CUDA
driver/toolkit differs), loading falls back to remapping every tensor onto
the CPU instead of crashing at import time.

Each model container ever runs on at most a single GPU (or CPU-only); there
is no multi-GPU support anywhere in this module.

## Logging

All logging in this process (this module's own ``logging.info``/``.debug``
calls, Flask/werkzeug request logs, uncaught tracebacks) goes to stdout/
stderr, which the host (``ContainerWrapper``) captures wholesale into a
``model.log`` file uploaded to MLflow - regardless of level. Routine
per-request access log lines (e.g. ``"POST /predict ... 200 -"``) are
downgraded from werkzeug's default INFO to DEBUG via
``_QuietWSGIRequestHandler`` below, so they don't drown out genuinely
important messages (model setup, evaluation results, errors, ...) in the
live host-terminal echo of container logs - they are still fully captured
in ``model.log`` either way.
"""

# --------------------------------------------------------------------------- #
#  Imports                                                                    #
# --------------------------------------------------------------------------- #
import contextlib
import io
import logging
import os
import pickle  # needed to serialise full activations
import signal
import sys
from typing import Any

import fsspec
import pyarrow as pa
from flask import Flask, jsonify, request
from werkzeug.serving import WSGIRequestHandler

# transformers is optional – the service still works without it
try:
    from transformers import AutoTokenizer  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    AutoTokenizer = None  # type: ignore[assignment]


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

# --------------------------------------------------------------------------- #
#  Flask setup & graceful shutdown                                            #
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
#  Werkzeug access-log noise reduction                                        #
# --------------------------------------------------------------------------- #
class _QuietWSGIRequestHandler(WSGIRequestHandler):
    """Logs routine HTTP access lines (e.g. ``"POST /predict ... 200 -"``) at DEBUG.

    Werkzeug's dev server normally logs every request at INFO level, which
    drowns out genuinely important application logs (model setup, evaluation
    results, errors, ...) coming from this same container. Downgrading access
    lines to DEBUG keeps them out of the "important" stream that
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
#  Load the pickled model                                                     #
# --------------------------------------------------------------------------- #
MODEL_PATH = "/data/model"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")


def _load_model_for_any_gpu_setup(path: str) -> Any:
    """Unpickles the model artifact, remapping to CPU if this container has no GPU.

    ``register.py`` already normalises artifacts to reference at most a
    single canonical GPU device (``cuda:0``) or ``cpu``. If this serving
    container has no GPU at all, plain ``pickle.load`` would raise while
    deserialising any CUDA tensor. In that case, this retries the load with
    every tensor remapped onto ``cpu`` instead of failing outright, so the
    same artifact can be served on a GPU or CPU-only host alike.

    Args:
        path (str): Path to the pickled model artifact.

    Returns:
        Any: The unpickled (and possibly device-remapped) model instance.
    """
    try:
        import torch

        cuda_available = torch.cuda.is_available()
    except ImportError:
        cuda_available = False

    logger.info("Loading model artifact from %s (cuda_available=%s)", path, cuda_available)

    if cuda_available:
        with open(path, "rb") as f:
            return pickle.load(f)

    logger.info("No CUDA device visible in this container; loading model with CPU remap.")

    class _CPURemapUnpickler(pickle.Unpickler):
        """Unpickler that redirects torch's CUDA-tensor loader through map_location='cpu'."""

        def find_class(self, module: str, name: str):
            if module == "torch.storage" and name == "_load_from_bytes":
                import torch as _torch

                return lambda b: _torch.load(io.BytesIO(b), map_location="cpu")
            return super().find_class(module, name)

    with open(path, "rb") as f:
        model_obj = _CPURemapUnpickler(f).load()

    # Best-effort: also move any top-level nn.Module attributes explicitly,
    # in case they weren't picked up purely by the storage remap above.
    try:
        import torch

        for attr_name, attr_val in list(vars(model_obj).items()):
            if isinstance(attr_val, torch.nn.Module):
                attr_val.to("cpu")
        if hasattr(model_obj, "device"):
            model_obj.device = torch.device("cpu")
    except Exception as exc:
        logger.warning("Post-load CPU remap of model attributes failed: %s", exc)

    return model_obj


model: Any = _load_model_for_any_gpu_setup(MODEL_PATH)

# --------------------------------------------------------------------------- #
#  Resolve TOKENIZER                                                          #
# --------------------------------------------------------------------------- #
# Preferred order:
#   1. The model object exposes an attribute `tokenizer`
#   2. AutoTokenizer can load one from MODEL_PATH (requires transformers)
tokenizer: Any | None
if hasattr(model, "tokenizer"):
    tokenizer = model.tokenizer  # type: ignore[attr-defined]
elif AutoTokenizer is not None:
    try:
        # MODEL_PATH may contain the original config files
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    except Exception:  # noqa: BLE001
        tokenizer = None
else:
    tokenizer = None


def _rows_from_table(table: pa.Table) -> list[str] | list[dict[str, Any]]:
    """Converts an Arrow table into model input, preserving all columns.

    Supports arbitrary multi-column ("columnar") datasets: every column of
    ``table`` is included in each row's dict. As a convenience for the common
    single-column plain-text case (e.g. legacy callers passing
    ``List[str]``), a table with exactly one column named ``"value"`` is
    unwrapped into a plain list of scalars so existing single-text models
    keep working unchanged.

    Args:
        table (pa.Table): The Arrow table read from the input request.

    Returns:
        Union[List[str], List[Dict[str, Any]]]: A list of plain scalars for the
            single-column ``"value"`` convenience case, otherwise a list of
            per-row dicts mapping column name to value.
    """
    if table.num_columns == 1 and table.column_names[0] == "value":
        return table.column(0).to_pylist()
    return table.to_pylist()


# --------------------------------------------------------------------------- #
#  REST endpoints                                                             #
# --------------------------------------------------------------------------- #
@app.route("/predict", methods=["POST"])
def predict_endpoint():
    """Runs inference for a single request.

    Reads input data from a shared-memory Arrow file identified by
    ``request_id``, passes them to the model, and writes the result to a
    corresponding output Arrow file.

    Query Parameters:
        request_id (str): UUID identifying the Arrow input and output filenames
            (``/dev/shm/request-<uuid>.arrow`` and
            ``/dev/shm/request-<uuid>-out.arrow``).

    JSON Body:
        model_params (dict): Model parameters compatible with the
            ``ParameterSchema`` defined in the selected model.

    Returns:
        flask.Response: On success ``{"status": "ok", "request_id": <uuid>}``;
            on failure ``{"error": <message>}`` with an appropriate HTTP status
            code. If model prediction raises an exception, a ``"traceback"``
            field is also included.
    """
    # ------------------------------------------------------------------ #
    # 1.  Read Arrow input                                               #
    # ------------------------------------------------------------------ #
    request_id = request.args.get("request_id", type=str)
    if not request_id:
        return jsonify({"error": "Missing request_id"}), 400

    in_path = f"/dev/shm/request-{request_id}.arrow"
    try:
        with fsspec.open(f"file://{in_path}", "rb") as src:
            reader = pa.RecordBatchFileReader(src)
            batches = [reader.get_record_batch(i) for i in range(reader.num_record_batches)]
    except Exception as exc:
        return jsonify({"error": f"Failed to read Arrow data: {exc}"}), 500

    # Every column present in the Arrow table is forwarded to the model,
    # supporting arbitrary multi-column ("columnar") datasets. A legacy
    # single "value" column is unwrapped into a plain scalar list.
    table = pa.Table.from_batches(batches)
    inputs: list[str] | list[dict[str, Any]] = _rows_from_table(table)

    model_params = request.get_json()

    # ------------------------------------------------------------------ #
    # 2.  Run the model                                                  #
    # ------------------------------------------------------------------ #
    try:
        result = model.predict(inputs, model_params)
        preds = result["predictions"]
        pa_arrays = [pa.array(preds, pa.string())]
        names = ["predictions"]

        for key, val in result.items():
            if key == "predictions":
                continue

            elif key == "activations" and val is not None:
                # Activations are pickled as a single blob
                acts_blob = pickle.dumps(val)
                acts_arr = pa.array([acts_blob] + [None] * (len(preds) - 1), type=pa.binary())
                pa_arrays.append(acts_arr)
                names.append(key)

            elif key == "logits" and val is not None:
                # Logits are 2D: [[logit_neg, logit_pos], ...] per sample
                # Use pa.list_(pa.float32()) to handle nested structure
                pa_arrays.append(pa.array(val, type=pa.list_(pa.float32())))
                names.append(key)

            elif key == "probabilities" and val is not None:
                # Probabilities are 1D scalars (max probability per sample)
                pa_arrays.append(pa.array(val, pa.float32()))
                names.append(key)

            elif val is not None:
                # Default: try as float32 scalars
                pa_arrays.append(pa.array(val, pa.float32()))
                names.append(key)

        table = pa.Table.from_arrays(pa_arrays, names=names)

    except Exception as exc:
        import traceback

        tb_str = traceback.format_exc()
        logger.error("predict_endpoint(): model.predict() failed: %s", exc)
        return jsonify(
            {
                "error": f"Model prediction failed: {exc}",
                "traceback": tb_str,
            }
        ), 500

    # ------------------------------------------------------------------ #
    # 4.  Write Arrow output                                             #
    # ------------------------------------------------------------------ #
    out_path = f"/dev/shm/request-{request_id}-out.arrow"
    try:
        with fsspec.open(f"file://{out_path}", "wb") as sink:
            with pa.RecordBatchFileWriter(sink, table.schema) as writer:
                writer.write_table(table)
    except Exception as exc:
        return jsonify({"error": f"Failed to write Arrow output: {exc}"}), 500

    # -------------------- delete input Arrow ---------------------- #
    with contextlib.suppress(FileNotFoundError):
        os.remove(in_path)

    return jsonify({"status": "ok", "request_id": request_id})


# --------------------------------------------------------------------------- #
#  tokenize – expose tokenisation to the host                                 #
# --------------------------------------------------------------------------- #
@app.route("/tokenize", methods=["POST"])
def tokenize_endpoint():
    """Tokenises an arbitrary batch of texts.

    JSON Body:
        texts (str | list[str]): Text or list of texts to tokenise.
        return_offsets_mapping (bool, optional): If True (default), includes
            ``offset_mapping`` in the response.

    Returns:
        flask.Response: On success::

            {
                "input_ids": [[...], ...],
                "offset_mapping": [[[start, end], ...], ...]  # if requested
            }

        On failure ``{"error": <message>}`` with HTTP 4xx/5xx.
    """
    if tokenizer is None:
        return jsonify({"error": "Tokenizer not available in this image"}), 500

    payload: dict[str, Any] | None = request.get_json(silent=True)
    if not payload or "texts" not in payload:
        return jsonify({"error": 'JSON body must contain key "texts"'}), 400

    texts: list[str] | str = payload["texts"]
    if isinstance(texts, str):  # allow single string for convenience
        texts = [texts]

    want_offsets: bool = bool(payload.get("return_offsets_mapping", True))

    try:
        encoded = tokenizer(
            texts,
            return_offsets_mapping=want_offsets,
            add_special_tokens=False,
            truncation=False,
        )
        response: dict[str, Any] = {"input_ids": encoded["input_ids"]}

        if want_offsets and "offset_mapping" in encoded:
            # Tuple pairs → lists for JSON serialisation
            response["offset_mapping"] = [
                [list(pair) for pair in sequence] for sequence in encoded["offset_mapping"]
            ]
        return jsonify(response)
    except Exception as exc:
        return jsonify({"error": f"Tokenisation failed: {exc}"}), 500


# --------------------------------------------------------------------------- #
#  Main                                                                       #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # We bind on all interfaces so that the Docker-host can reach the service.
    # request_handler=_QuietWSGIRequestHandler downgrades routine per-request
    # access logs to DEBUG (see class docstring above).
    app.run(
        host="0.0.0.0",
        port=6000,
        debug=False,
        use_reloader=False,
        request_handler=_QuietWSGIRequestHandler,
    )
