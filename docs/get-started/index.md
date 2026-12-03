---
icon: material/compass-outline
---

# Get Started

This section walks you through everything needed to go from a fresh checkout of
the repository to a completed fuzzing campaign you can inspect in MLflow and
Streamlit.

!!! abstract "In short"
    1. Install Docker and the VS Code Dev Containers extension.
    2. Clone the repository, configure read-only data volumes, and start the
       development containers.
    3. Attach VS Code to `fuzz-app`; `uv` and `vexeed` are already installed.
    4. Parse a dataset, register a model, and run your first campaign with
       `vexeed`.
    5. Inspect the results in MLflow and the
       [Streamlit dashboard](../streamlit-and-visualizations/index.md).

!!! tip "New to fuzzing or metamorphic testing?"
    Skim [Core Concepts](../concepts/core.md) first. It explains, in plain
    language, the ideas the rest of this guide assumes you already
    know — mutation, coverage, the seed pool, and metamorphic oracles.

## :material-format-list-checks: Prerequisites

| Requirement | Why it's needed |
|---|---|
| Git | Required to clone the repository. |
| Docker Engine with Compose | Runs the app, MLflow, database, object store, and model containers. |
| VS Code | Recommended development environment for attaching to `fuzz-app`. |
| Dev Containers extension | Lets VS Code open a shell and workspace inside `fuzz-app`. |
| NVIDIA Container Toolkit | Optional; required for GPU-accelerated model containers. |

!!! info
    You do not need to install Python, `uv`, PyTorch, Transformers, or any
    other ML dependency on the host. The app image installs the locked Python
    environment during the Docker build.

## :material-map-marker-path: Roadmap

Follow these pages in order the first time you set up the project.

### :material-lightbulb-on-outline: Core Concepts (recommended first read)

Understand *why* the tool works the way it does — mutation, coverage-guided
search, the seed pool, and metamorphic testing — before looking at any
configuration file.

[Go to Core Concepts](../concepts/core.md)

### :material-download-outline: Installation

Clone the repository, configure data mounts, start Docker, and attach VS Code
to the running `fuzz-app` container.

[Go to Installation](installation.md)

### :material-cog-outline: Configuration

Understand the optional `.env` settings and mount your dataset directory into
the app and model containers.

[Go to Configuration](configuration.md)

### :material-rocket-launch-outline: Running Your First Campaign

Parse a dataset, register a model, sanity-check it with a prediction, and run
your first coverage-guided fuzzing campaign — all with the bundled IMDB
example configuration.

[Go to Running Your First Campaign](quickstart.md)

### :material-eye-outline: Viewing Results

Learn the difference between MLflow and the Streamlit dashboard, and when to
use each.

[Go to Viewing Results](view_the_results.md)

### :material-database-export: Exporting MLflow Runs

Share a completed campaign with a colleague who uses a different MLflow
server.

[Go to Exporting MLflow Runs](export_mlflow.md)

!!! tip "Already set up?"
    If `vexeed doctor` already reports a healthy environment, you can skip
    straight to [Running Your First Campaign](quickstart.md).

## :material-book-open-page-variant-outline: Beyond the basics

Once your first campaign is running, these sections go further:

- **[Tutorials](../tutorials/bring_your_own_dataset.md)** — bring your own
  dataset or model, or write a custom mutation/oracle/coverage strategy.
- **[Reference](../reference/cli.md)** — every CLI command, every
  configuration field, every environment variable, and a
  [Troubleshooting & FAQ](../reference/troubleshooting.md) page.
