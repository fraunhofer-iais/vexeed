---
icon: material/database-export
---

# Exporting MLflow Runs

If a colleague uses a different MLflow server than you, you can export a
completed run and import it into their server. MLflow does not support this
natively, so this guide uses the external
[`mlflow-export-import`](https://github.com/mlflow/mlflow-export-import)
library.

## :material-package-variant-closed: Setup

Use a separate virtual environment for this tool so it doesn't interfere with
the project's own dependencies.

```bash
python -m venv mlflow-export-env
source mlflow-export-env/bin/activate
pip install git+https://github.com/mlflow/mlflow-export-import/#egg=mlflow-export-import
```

Point the tool at the MLflow server that currently holds the run you want to
export or the one you want to import into:

=== "Linux / macOS"

    ```bash
    export MLFLOW_TRACKING_URI=http://localhost:5005
    ```

=== "Windows (PowerShell)"

    ```powershell
    $env:MLFLOW_TRACKING_URI = "http://localhost:5005"
    ```

!!! tip
    Run [`vexeed doctor`](../reference/cli.md#doctor) in the tool's own environment
    first to confirm which tracking URI your campaigns are currently using —
    that's the value you'll want to export from.

## :material-export: Export a run

```bash
export-run \
  --run-id RUNID_YOU_WANT_TO_EXPORT \
  --output-dir DIR_YOU_WANT_TO_SAVE_THE_EXPORT_TO
```

| Argument | Description |
|---|---|
| `--run-id` | The MLflow run ID, visible in the run's MLflow UI page or its URL. |
| `--output-dir` | A local directory where the exported run bundle (params, metrics, tags, artifacts) will be written. |

## :material-import: Import a run

Set `MLFLOW_TRACKING_URI` to the **target** server, then run:

```bash
import-run \
  --run-id RUNID_YOU_WANT_TO_IMPORT \
  --input DIR_YOU_WANT_TO_IMPORT_FROM \
  --experiment-name NAME_WHERE_IT_WILL_BE_SAVED
```

| Argument | Description |
|---|---|
| `--run-id` | The original run ID from the export step. |
| `--input` | The directory produced by `export-run`. |
| `--experiment-name` | The experiment name to create/use on the destination server. |

!!! warning
    Importing does not merge into an existing run — it creates a **new** run
    on the destination server under the specified experiment. The original
    run ID is preserved as metadata but the imported run will have its own ID.

!!! info "Large artifacts"
    Campaigns with large artifacts (e.g. many defect-corpus entries, SHAP
    values, or profiling data) can take a while to export/import. This is
    expected — the tool copies every artifact file, not just metrics.

For advanced options (batch export/import of entire experiments, filtering by
tags, etc.), see the
[official documentation](https://github.com/mlflow/mlflow-export-import/blob/master/README_single.md#export-run).
