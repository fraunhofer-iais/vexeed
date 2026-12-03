---
icon: material/connection
---

# Host and Container Communication

The tool runs testing logic on the host and model code inside Docker.
These environments communicate through two mechanisms:

- Apache Arrow files in shared memory for batches and model outputs; and
- a Flask HTTP service for requests, control parameters, and responses.

This design avoids placing potentially large text batches, tensors, or
activation arrays in HTTP request bodies.

## :material-lan-connect: Docker network

The Docker Compose configuration creates the shared `vexeed_net` network, and
the host attaches each model container to it.

If the network doesn't exist, the model container cannot start. Restart the
development stack with `./start.sh` so Compose can create `vexeed_net`.

## :material-memory: Shared-memory data transfer

The host and model container share `/dev/shm`.

For a prediction request, the host serializes input rows to an Arrow file in
that shared location. It generates a unique request identifier and sends the
identifier to the model container through HTTP.

The container reads the corresponding Arrow input file, performs prediction,
and writes another Arrow file containing the results. The host reads the result
file and removes the temporary request files.

The request identifier prevents concurrent requests from reading each other's
data.

!!! info
    Shared-memory files are temporary transport files, not experiment artifacts.
    Persistent results are written separately through MLflow and the stores.

## :material-target: Prediction requests

The prediction endpoint receives a request identifier and prediction parameters.

The host accepts several input shapes, including a list of values, a list of
row dictionaries, a dictionary of columns, and a pandas DataFrame. It
normalizes these into row dictionaries before writing Arrow data.

For the common single-value case, the transferred rows use a `value` column:

```python
[
    {"value": "A positive movie review."},
    {"value": "A negative movie review."},
]
```

For multi-column data, each row keeps its named fields:

```python
[
    {
        "image": image_bytes,
        "caption": "A photograph of a city street.",
    }
]
```

The container forwards a single `value` column to legacy single-input models as
a plain list. Multi-column data is forwarded as a list of dictionaries.

## :material-chart-box-outline: Prediction results

A prediction result must contain predictions and probabilities. Models may also
return logits and activations.

Activations can be large and have varying shapes. The container serializes all
activations into one pickle payload and places it in the first row of the Arrow
result. The host restores the payload after reading the result.

Fuzzing campaigns request activations because coverage metrics depend on
them, as described in [The Fuzzing Loop](fuzzing_loop.md). Ordinary
prediction campaigns usually do not request them.

!!! warning
    If a model cannot return activations, activation-based coverage metrics
    cannot be used for that model.

## :material-package-variant-closed: Registration requests

Registration uses the same container mechanism but may additionally transfer
configured training, validation, and test splits.

The host writes one Arrow file per available split. Each file includes metadata
that identifies input columns and label columns. The registration service reads
these files and builds the dataset structure passed to the model's `setup()`
method.

The registration service then:

1. discovers the model class in the supplied model module;
2. creates one model instance;
3. calls [`setup(datasets, params)`](model_integration.md);
4. retrieves the model signature;
5. serializes the prepared model and signature into a temporary artifact
   directory; and
6. returns the artifact directory path to the host.

The host collects those artifacts and stores the resulting
[model archive](storage.md).

## :material-image-outline: Transport encoding

Before data is written to Arrow, values are converted to transport-safe forms.

Strings, bytes, numbers, booleans, lists, and dictionaries can be transferred
directly. Images are encoded as bytes. NumPy arrays are serialized into bytes
while preserving their shape and data type.

This encoding is shared by prediction and registration paths, so a model sees
the same representation whether data arrives during training or inference.

## :material-heart-pulse: Container readiness

After starting a container, the host waits for the model service to become
available on port `6000`.

The host first checks whether a TCP connection can be established. It then
performs a lightweight HTTP probe. The result is cached after the service has
been confirmed ready.

In debug mode, the container starts with `debugpy` and waits for a debugger to
attach before executing model code.

!!! tip
    Debug mode is intended for model-development problems. It deliberately
    waits longer for container readiness so that a debugger can connect.

## :material-console-line: Container log capture

While a model container is running, the host continuously streams its combined
stdout/stderr into a local `model.log` file, using the same temporary log
directory as the host process's own `debug.log`, `warning.log`, and
`error.log`. This means `model.log` is automatically uploaded to MLflow
alongside those files once the campaign finishes — see
[MLflow Reference](../reference/mlflow_reference.md#logs) — without requiring
any separate upload step.

Every captured line is also inspected for the container's own `"- LEVEL -"`
log tag. Lines tagged `DEBUG` (for example routine per-request access logs)
are written to `model.log` only. Everything else — `INFO`/`WARNING`/`ERROR`/
`CRITICAL` lines, and untagged output such as an uncaught traceback — is
additionally echoed live to the host terminal, colored distinctly from the
host's own log output, so it is obvious at a glance when a line originates
from the model container rather than the host process itself.

!!! tip
    `model.log` captures everything the model container prints during
    registration or prediction, including anything the model's own
    `setup()`/`predict()` code logs. Check it first when a model behaves
    unexpectedly inside the container but the host-side logs look
    unremarkable.

## :material-close-circle-outline: Shutdown

The container services handle `SIGTERM` and exit cleanly when Docker stops the
container.

When the host unloads a model, it stops the container and removes the temporary
model directory. Request Arrow files are removed after successful result
processing whenever possible.
