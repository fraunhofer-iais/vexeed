---
icon: material/variable
---

# Environment Variables Reference

All environment variables are read from your active `.env` file (or real
process environment variables, which take priority — see
[The `.env` file](../get-started/configuration.md#the-env-file)).
This page lists every variable the tool reads.

## :material-account-key-outline: Core variables

| Variable | Required | Used for |
|---|---|---|
| `USERNAME` | :material-check: Yes | Names the model container (`fuzz-model-<USERNAME>`) and resolves `${USERNAME}` in dataset paths. The local Compose stack uses the fixed `fuzz-mlflow` service name for MLflow. |
| `API_KEY` | Only for `type: LLM` mutations | Runtime credential for the OpenAI-compatible GenAI endpoint. It is read by the campaign code and is not part of the campaign configuration. |
| `SEED` | Recommended | Default random seed injected into `registration.seed` for reproducible training/evaluation. |

## :material-chart-box-outline: MLflow connectivity

| Variable | Required | Used for |
|---|---|---|
| `MLFLOW_HOST` | Recommended | Combined with `MLFLOW_PORT` to derive the tracking URI (`http://HOST:PORT`) when `MLFLOW_TRACKING_URI` is not set. |
| `MLFLOW_PORT` | Recommended | See above. |
| `MLFLOW_TRACKING_URI` | Optional | Overrides the host/port derivation entirely. Takes priority over `MLFLOW_HOST`/`MLFLOW_PORT`, but is itself overridden by the CLI's `--mlflow-uri` flag. |

See [MLflow connectivity](../get-started/configuration.md#mlflow-connectivity)
for the full resolution order, and [`doctor`](cli.md#doctor)
to check which URI is currently active.

## :material-domain: Domain / artifact namespacing

| Variable | Required | Used for |
|---|---|---|
| `DOMAIN` | Optional | Default domain namespace used when registering data/model/image artifacts and when a `Model.Spec` or `TableSet.Spec` doesn't specify one explicitly. |
| `DEFAULT_DOMAIN` | Optional | Used as a fallback for model reference resolution in some code paths. Parsed data artifacts and general identifiers currently fall back to `localhost` when `DOMAIN` is unset. |

## :material-expansion-card-variant: GPU allocation

| Variable | Required | Used for |
|---|---|---|
| `FUZZ_GPU` | Optional | Controls app-stack GPU exposure: `auto` (default), `on`, or `off`. `on` requires an NVIDIA Docker runtime; `off` forces CPU-only model images and containers. |
| `FUZZ_TORCH_VARIANT` | Optional | Forces the PyTorch build installed in the app image: `cpu`, `cu126`, `cu129` or `cu130`. Unset (default), `start.sh` picks the newest build that supports the host's GPUs and driver. Model images always reuse the app's torch version and build. |
| `VEXEED_GPU_DEVICE_ID` | Optional | Pins the model container to a specific GPU index (e.g. `0`) instead of relying on automatic selection. Without it, the host picks the GPU with the most free VRAM at container-start time via NVML. Only a single GPU is ever attached to a model container. |

See [GPU device allocation](../get-started/configuration.md#gpu-device-allocation)
and [PyTorch wheel selection](../get-started/configuration.md#pytorch-wheel-selection)
for the resolution rules.

## :material-database-outline: Backing database and object storage

The local Docker stack runs Postgres and MinIO for you. On the first start,
`./start.sh` writes the user names, database name, passwords, and bucket name
to `.env` (it never overwrites values that are already set), so you normally
don't need to change these. See [The `.env` file](../get-started/configuration.md#the-env-file).

| Variable | Required | Used for |
|---|---|---|
| `POSTGRES_USER` | Yes, for any store access | Postgres username backing the SQL metadata store (data/image/model artifact metadata). |
| `POSTGRES_PASSWORD` | Yes, for any store access | Postgres password. |
| `POSTGRES_HOST` | Yes, for any store access | Postgres host. |
| `POSTGRES_PORT` | Yes, for any store access | Postgres port. |
| `POSTGRES_DB` | Yes, for any store access | Postgres database name. |
| `S3_HOST` | Only for S3-backed storage | If `S3_HOST`, `S3_USERID`, `S3_PASSWORD`, and `S3_BUCKET` are all set, the tool uses an S3-compatible backend (e.g. MinIO) instead of the local `artifacts/` directory for storing artifact content. |
| `S3_USERID` | Only for S3-backed storage | S3 access key ID. |
| `S3_PASSWORD` | Only for S3-backed storage | S3 secret access key. |
| `S3_BUCKET` | Only for S3-backed storage | Target S3 bucket name. |
| `S3_PORT` | Optional | S3 endpoint port, if not part of `S3_HOST`. |
| `S3_SECURE` | Optional | Whether to use TLS when connecting to the S3 endpoint. |

!!! info
    Metadata (artifact identity, versions, lineage) always lives in the SQL
    store regardless of whether artifact *content* is stored locally or in
    S3. See [Local and object storage](../architecture/storage.md#local-and-object-storage).

## :material-check-decagram-outline: Verifying your setup

```bash
vexeed doctor
```

reports which variables are missing, present-but-unused (`SKIPPED`), or
confirmed working, and checks Docker reachability. It displays MLflow's current
tracking URI but does not make a network connectivity check.

## :material-map-marker-path: See also

- [Configuration](../get-started/configuration.md) — full walkthrough of
  creating a `.env` file and using `${VARIABLE}` placeholders in YAML.
- [CLI Reference](cli.md) — the `--env-file` flag for using multiple
  environments.
