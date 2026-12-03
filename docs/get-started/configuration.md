---
icon: material/cog-outline
---

# Configuration

The tool is configured through two layers:

1. an optional **`.env` file** with secrets and machine-specific settings; and
2. **YAML campaign configs** (under `configs/`) that reference those settings
   with `${VARIABLE}` placeholders.

This page explains both.

## :material-file-key-outline: The `.env` file

`start.sh` creates `.env` automatically when it is missing. The script also
generates local Postgres and MinIO passwords. Create or edit the file when you
need to provide the local database host/port, your own passwords, an LLM API
key, or other overrides.

```bash

### File: .env

POSTGRES_USER=fuzz
POSTGRES_DB=fuzz
POSTGRES_HOST=fuzz-db
POSTGRES_PORT=5444
POSTGRES_PASSWORD=choose-a-local-password
S3_USERID=fuzz
S3_PASSWORD=choose-another-local-password
S3_BUCKET=artifacts
API_KEY=sk-your-genai-api-key
SEED=42
FUZZ_GPU=auto
```

| Variable | Required | Used for |
|---|---|---|
| `USERNAME` | Required for direct CLI use | Names the model container and is used by `${USERNAME}` placeholders in dataset paths. The local `start.sh`/Compose workflow derives this identity from `FUZZ_USER`. |
| `FUZZ_USER` | Optional (startup script) | Overrides the host username used by `start.sh` when it derives the container identity. It is mapped to the runtime `USERNAME` inside the containers. |
| `API_KEY` | Only for LLM mutations | Authenticates against the OpenAI-compatible GenAI endpoint used by `type: LLM` mutations. |
| `SEED` | Recommended | Default random seed injected into `registration.seed` for reproducible training. |
| `POSTGRES_PASSWORD` | Generated if absent | Password for the local Postgres service. Set it before the first start if you need a fixed value. |
| `S3_PASSWORD` | Generated if absent | Password for the local MinIO service. Set it before the first start if you need a fixed value. |
| `FUZZ_GPU` | Optional | `auto` (default), `on`, or `off` for local model-container GPU access. |
| `DOMAIN` / `DEFAULT_DOMAIN` | Optional | Default domain namespace used when registering data/model artifacts. |

!!! info "Looking for the full list?"
    This table covers the variables you'll set day-to-day. For every
    variable the tool reads — including the Postgres and S3 backing-store
    settings, and the optional GPU-selection override — see the
    [Environment Variables Reference](../reference/environment_variables.md).

!!! info "MLflow is provided by Docker"
    The local stack exposes MLflow at `http://localhost:5005`. Inside
    `fuzz-app`, Compose sets the tracking URI to the `fuzz-mlflow` service, so
    you normally do not need `MLFLOW_HOST`, `MLFLOW_PORT`, or
    `MLFLOW_TRACKING_URI` in `.env`.

!!! danger "Never commit secrets"
    `.env` is ignored by Git. Keep passwords and `API_KEY` private and never
    share them in screenshots.

## :material-code-braces: Variable expansion in YAML configs

Every campaign configuration file supports `${VARIABLE}` placeholders, which
are expanded against your environment **at load time**, before validation.

```yaml

### configs/IMDB_Distilbert.yml (excerpt)

parsing:

  - logging:
      console_level: "INFO"
    artifact:
      name: "IMDB"
      modality: "tabular"
      sources:

        - path: "/data/dataset/IMDB.parquet"

mutation_strategy:
  genai_client:

registration:

  - seed: ${SEED}

```

This keeps configuration files shareable between team members without hard-
coding personal paths, keys, or seeds.

## :material-toggle-switch-outline: Using multiple environments

If you need to point the same configuration at a different environment
(e.g. a staging MLflow server, or a different dataset location), pass an
alternative env file with the global `--env-file` flag — it must come
**before** the sub-command:

```bash
vexeed --env-file .env.staging fuzzing configs/IMDB_Distilbert.yml
```

You can also override the MLflow tracking URI or console log level for a
single run without touching any file:

```bash
vexeed --mlflow-uri http://localhost:5005 --log-level DEBUG \
    fuzzing configs/IMDB_Distilbert.yml
```

## :material-connection: MLflow connectivity

When running inside `fuzz-app`, Compose supplies the local tracking URI. For
an external MLflow server, the tracking URI used for a run is resolved in this
order:

1. `--mlflow-uri` CLI flag (highest priority);
2. `MLFLOW_TRACKING_URI` in your `.env`;
3. derived from `MLFLOW_HOST` + `MLFLOW_PORT` as `http://HOST:PORT`;
4. MLflow's own local default, if none of the above are set.

Run [`vexeed doctor`](../reference/cli.md#doctor) at any time to see which MLflow
URI the current process has configured. The command does not verify network
connectivity to that endpoint.

## :material-folder-lock-open-outline: Mounting datasets into containers

Model registration and prediction run inside
[Docker containers](../architecture/host_container_communication.md), which
only have access to directories that have been explicitly mounted as
**read-only volumes**.

Add every host directory referenced by a `parsing[].artifact.sources[].path` (or any
other path a model needs to read) to the active file:

```text
docker/readonly_volumes
```

One path per line, for example:

```text
/Users/name/data:/data/dataset
```

!!! warning
    If a path used inside a config isn't listed here, the model container will
    fail to find the file even though it exists on the host. The path in the
    YAML must be the container-side path from the volume entry.

## :material-expansion-card-variant: GPU device allocation

Model containers request GPU access through Docker's NVIDIA device requests
and a single GPU device ID. Unlike device IDs, this selection is **not** something you
configure per-campaign in YAML — it is resolved by the host once, right
before a model container starts.

By default, GPU selection is fully automatic:

1. If the `VEXEED_GPU_DEVICE_ID` environment variable is set (in your `.env`
   file or as a real process environment variable), that GPU index is used
   as-is, e.g. `VEXEED_GPU_DEVICE_ID=0`.
2. Otherwise, the host queries the machine via NVML and picks the GPU with
   the most free VRAM at the moment the container starts.
3. If no GPU can be detected — no NVML available, no GPU present on the
   host, or the `nvidia` Docker runtime itself isn't installed — the
   container falls back to running **CPU-only** instead of failing outright.

!!! info
    Only a **single** GPU is ever attached to a model container. The tool
    does not split a batch across multiple GPUs — doing so would require
    rebuilding how input batches are partitioned and rejoined, which isn't
    worth the added complexity for the container sizes this tool targets.

!!! tip
    Set `VEXEED_GPU_DEVICE_ID` explicitly if you want to pin a campaign to a
    specific GPU instead of relying on automatic selection — for example on a
    shared multi-GPU host where you want to avoid contending with another
    process. See the
    [Environment Variables Reference](../reference/environment_variables.md#gpu-allocation).

### :material-package-down: PyTorch wheel selection

The PyTorch build is chosen **once per machine** by `start.sh`, before the app
image is built. It reads the lowest compute capability across all GPUs and the
driver version via `nvidia-smi` and picks the newest build that supports them:

| Build | Chosen when | GPUs |
|---|---|---|
| `cu130` | compute capability ≥ 7.5 and driver ≥ 580 | Turing … Blackwell |
| `cu129` | compute capability ≥ 10.0 and driver < 580 | Blackwell |
| `cu126` | compute capability ≥ 5.0 and driver ≥ 525 | Maxwell (e.g. Titan X) … Hopper |
| `cpu` | no (supported) GPU, or `FUZZ_GPU=off` | — |

The app image installs it as a uv extra (`uv sync --extra <build>`, see
`[project.optional-dependencies]` in `pyproject.toml`). Model images then install
**the same torch version from the same wheel index** as the app, so both sides
always agree. Set `FUZZ_TORCH_VARIANT` to force a specific build.

The build and torch version are included in the generated model-image tag, so
an image built for a different variant or version is never reused.

## :material-code-json: Editor validation and autocomplete

Every campaign section (`parsing`, `registration`, `prediction`, `bestOfN`,
`fuzzing`) and every registered [strategy](../architecture/strategy_system.md)
(mutations, oracles, coverage metrics, fitness functions, termination
criteria, seed-selection strategies — including anything you've added under
`custom_strategies/`) can be exported as a single JSON Schema:

```bash
vexeed schema
```

This writes the schema to:

```text
cache/vexeed-config.schema.json
```

A schema-aware editor can use this file to underline unknown fields, missing
required fields, and wrong types directly in a `.yml` config, and to offer
autocomplete for values like `mutation_strategy.mutations[].type` or
`coverage_model[].style` — before you ever run `vexeed validate`.

!!! warning "This requires a YAML extension — plain editors won't pick it up"
    Generating the schema is necessary but **not sufficient** on its own.
    Most editors, including VS Code's built-in YAML support, do not apply
    JSON Schema validation, schema-aware syntax highlighting, or autocomplete
    to `.yml` files unless a YAML extension capable of consuming JSON Schema
    mappings is installed. Without such an extension, `vexeed schema`
    produces a file that nothing in your editor actually reads.

    For VS Code, install the
    [YAML extension by Red Hat](https://marketplace.visualstudio.com/items?itemName=redhat.vscode-yaml)
    (`redhat.vscode-yaml`). Other editors typically need an equivalent
    JSON-Schema-aware YAML plugin.

Once the extension is installed, tell it where to find the schema. For VS
Code with the Red Hat YAML extension, add this to `.vscode/settings.json`
(create the file if it doesn't already exist):

```json
{
  "yaml.schemas": {
    "./cache/vexeed-config.schema.json": ["configs/*.yml", "configs/*.yaml"]
  }
}
```

Adjust the glob pattern if your configs live somewhere other than `configs/`.

!!! tip
    Re-run `vexeed schema` any time you add or change a
    [custom strategy](../architecture/strategy_system.md#adding-custom-strategies).
    The command runs the same strategy discovery used by `vexeed strategies`
    and every campaign command, so the regenerated schema always reflects
    your current `custom_strategies/` folder.

!!! info
    This is purely an editor convenience and has no effect on how vexeed
    itself loads or validates a config at runtime. Always run
    [`vexeed validate`](../reference/cli.md#validate) before a real campaign
    — it performs the actual Pydantic validation, independent of whether a
    schema was ever generated or an editor extension is installed.

!!! success "Next step"
    With `.env` configured and `vexeed doctor` fully green, continue to
    [Running Your First Campaign](quickstart.md).
