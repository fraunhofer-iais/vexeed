---
icon: material/view-dashboard-outline
---

# Streamlit and Visualizations

![Steamlit Overview Page](../assets/streamlit/streamlit-overview.jpg)

The Streamlit dashboard provides an interactive interface for inspecting ML
fuzzing and Best-of-N campaign results stored in MLflow.

Use the dashboard to select runs, inspect campaign configuration and artifacts,
analyse discovered error candidates, reproduce model predictions, create new
mutation chains, and inspect seed-pool behaviour.

## :material-play-circle-outline: Typical workflow

1. Open **Overview**.
2. Select a completed MLflow run and click **Load data**.
3. Inspect campaign metadata, configuration, coverage, and available artifacts.
4. Open **Seed Visualizer** to inspect discovered error candidates.
5. Use **SHAP Explanations** to investigate token-level model behaviour.
6. Use **Model Inference** to create and test additional mutation chains.
7. When campaign analytics are enabled, use **Seed Pool Analysis** to inspect
   search behaviour, diversity, turnover, fitness, and mutation effectiveness.

!!! info
    Dashboard pages share the currently selected MLflow run. Load a run in
    **Overview** before using pages that display run-specific results.

## :material-folder-open-outline: Required artifacts

| Dashboard page | Main artifact or requirement |
|---|---|
| Overview | MLflow metadata and `configuration/config.yml` |
| Seed Visualizer | `defectcorpus/defectcorpus.csv` |
| SHAP Explanations | `shap_values/` artifacts or a locally runnable model |
| Model Inference | Defect corpus and registered model |
| Model Coverages | `coverage/coverage.csv` |
| Seed Pool Analysis | `seedpool/` analytics artifacts |
| Stores Browser | Access to the data, image, and model stores |

!!! warning
    A dashboard page may show no data if the selected campaign did not produce
    its required artifact. This does not necessarily mean that the campaign
    failed.

!!! tip
    Capture screenshots using a representative completed campaign. Do not
    include API keys, internal URLs, access tokens, or sensitive input data.