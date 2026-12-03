---
icon: material/download-outline
---

# Installation

The local development setup runs the application and its supporting services
in Docker. The Python environment, including `uv`, is installed in the
`fuzz-app` image, so you do not need to install Python dependencies on your
host.

## :material-numeric-1-circle-outline: Install the host prerequisites

Install and start Docker Desktop (or another Docker Engine with Compose) on
your development machine. Verify that Docker is available:

```bash
docker version
docker compose version
```

If you want GPU-accelerated model containers, also install the NVIDIA
Container Toolkit on a Linux host. The startup script automatically uses a GPU
when one is available and otherwise runs CPU-only; set `FUZZ_GPU=on` in
`.env` to require a GPU.

## :material-numeric-2-circle-outline: Clone the repository

```bash
git clone https://github.com/fraunhofer-iais/vexeed.git
cd vexeed
```

## :material-numeric-3-circle-outline: Configure read-only data volumes

The app container can only read host datasets and model files that are listed
in `docker/readonly_volumes`. Create the active file from the example:

```bash
cp docker/readonly_volumes.example docker/readonly_volumes
```

Add one mount per line. A host path without a second path is mounted at the
same absolute path in the container:

```text
/absolute/path/to/IMDB
```

To use a different path inside the container, use
`host-path:container-path`:

```text
/Users/name/data:/data/dataset
```

Use the container-side path in the YAML config (`/data/dataset/...` in the
second example; the bundled configs expect `/data/dataset/IMDB.parquet`).
Every entry is mounted read-only. The file is ignored by Git, so local paths
stay local.

## :material-numeric-4-circle-outline: Start the development containers

From the repository root, run:

```bash
./start.sh
```

The script builds the images, starts Postgres, MinIO, MLflow, and `fuzz-app`,
and creates `data/db` and `data/artifacts` for local persistence. It also
generates local database and object-store passwords in `.env` when they are
not already present.

MinIO is built from its official upstream source during this step. The default
source tag is `RELEASE.2025-09-07T16-13-09Z`; set `MINIO_VERSION` in `.env` to
use another upstream tag or commit.

Keep this terminal open while developing. Press `Ctrl+C` to stop the stack.
To start it in the background instead, use the generated compose file through
the script:

```bash
./start.sh up -d --build
```

Once the stack is running, the local services are available at:

- MLflow: <http://localhost:5005>
- Streamlit dashboard: <http://localhost:8501>
- MinIO console: <http://localhost:9001>

## :material-numeric-5-circle-outline: Set up VS Code

Install the [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)
in VS Code. Open the cloned repository, then attach to the running app:

1. Open the Command Palette (`Ctrl+Shift+P` or `Cmd+Shift+P`).
2. Run **Dev Containers: Attach to Running Container...**.
3. Select `fuzz-app`.
4. Open `/app` if VS Code asks for the workspace folder.

Use the VS Code terminal in the attached container for all project commands.
The image already contains `uv`, the project virtual environment, and the
`vexeed` command:

```bash
uv --version
vexeed --help
```

There is no host-side `uv sync` step. The Docker build runs `uv sync` while
building the app image, and `/opt/venv` remains available when `/app` is
mounted from the checkout.

## :material-numeric-6-circle-outline: Optional environment settings

You only need to edit `.env` when the defaults are not suitable. `start.sh`
creates the file and supplies local values for the Postgres and MinIO
credentials automatically. To choose your own credentials, create or edit
`.env` before starting the stack, for example:

```dotenv
POSTGRES_USER=fuzz
POSTGRES_DB=fuzz
POSTGRES_HOST=fuzz-db
POSTGRES_PORT=5444
POSTGRES_PASSWORD=choose-a-local-password
S3_USERID=fuzz
S3_PASSWORD=choose-another-local-password
S3_BUCKET=artifacts
```

For campaigns using LLM mutations, also add `API_KEY`. Keep `.env` private and
never commit it. See [Configuration](configuration.md) for campaign variables
and alternative settings.

!!! success "Next step"
    Attach VS Code to `fuzz-app`, then continue to
    [Configuration](configuration.md) and
    [Running Your First Campaign](quickstart.md).
