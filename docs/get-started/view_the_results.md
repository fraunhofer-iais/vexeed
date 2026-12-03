---
icon: material/eye-outline
---

# Viewing Results

After a campaign finishes, its configuration, metrics, coverage values,
defect corpus, and profiling data are all stored as an MLflow run. There are
two complementary ways to inspect them.

| Tool | Best for |
|---|---|
| **MLflow** | Comparing runs, browsing metrics/params, reviewing high-level metadata. |
| **Streamlit dashboard** | Inspecting individual defect candidates, mutation lineages, coverage charts, and SHAP explanations. |

## :material-chart-box-outline: MLflow

MLflow stores every campaign run and its associated metadata, and is the best
place to compare multiple campaigns side by side.

1. Open the MLflow UI in your browser:

    ```text
    http://localhost:5005/
    ```

2. Select the experiment matching your campaign type (`Fuzzing`,
   `BestOfNJailbreaking`, `ModelRegistration`, `Prediction`, or
   `DataParsing`).
3. Open your run to inspect its parameters, metrics, tags, and artifacts.

!!! warning "Nothing loads?"
    If the page doesn't respond, check the port and status of your
    `fuzz-mlflow` container, and confirm your MLflow tracking URI
    with:

    ```bash
    vexeed doctor
    ```

!!! info "What MLflow does *not* do well"
    MLflow is not designed for inspecting individual test cases — for
    example, walking through a specific defect's mutation history token by
    token. That's what the Streamlit dashboard is for.

## :material-view-dashboard-outline: Streamlit dashboard

The Streamlit dashboard is built specifically for reviewing individual
error candidates, seed-pool behaviour, model coverage, and SHAP explanations
produced by a campaign.

1. The dashboard is started automatically by `fuzz-app`. Open:

    ```bash
    http://localhost:8501
    ```

2. In **Overview**, select the MLflow run you want to inspect and click
   **Load data**.

From there you can navigate to:

- **[Error Candidates](../streamlit-and-visualizations/seed_visualizer.md)** —
  inspect mutation lineages leading to defects;
- **[SHAP Explanations](../streamlit-and-visualizations/shap_explanations.md)** —
  token-level attributions for a candidate;
- **[Model Inference](../streamlit-and-visualizations/model_inference.md)** —
  manually create and score new mutation chains;
- **[Model Coverages](../streamlit-and-visualizations/model_coverages.md)** —
  view recorded coverage metrics;
- **[Seed Pool Analysis](../streamlit-and-visualizations/seed_pool_analysis.md)** —
  available only when `analytics: true` was set on the fuzzing campaign;
- **[Stores Browser](../streamlit-and-visualizations/stores_browser.md)** —
  browse data, image, and model store metadata.

See [Streamlit and Visualizations](../streamlit-and-visualizations/index.md)
for a full page-by-page reference.

!!! tip "Full field reference"
    See the [MLflow Reference](../reference/mlflow_reference.md) for a complete
    breakdown of every run status, metric name, and artifact recorded there.

!!! tip
    Enable `analytics: true` on future fuzzing campaigns if you want to use
    the **Seed Pool Analysis** page — it is not recorded by default.

!!! success "Next step"
    If you need to share a campaign with someone using a different MLflow
    server, see [Exporting MLflow Runs](export_mlflow.md).
