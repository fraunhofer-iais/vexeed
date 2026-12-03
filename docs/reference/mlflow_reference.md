---
icon: material/chart-box-outline
---

# MLflow Reference

Every campaign run — [Data Parsing](../campaigns/data_parsing.md), [Model Registration](../campaigns/model_registration.md), [Model Prediction](../campaigns/model_prediction.md), [Coverage-Guided Fuzzing](../campaigns/model_fuzzing.md), and [Best-of-N Testing](../campaigns/best_of_n.md) — is recorded as one MLflow run. This page is a field-by-field reference for what ends up there: run status, configuration, per-iteration metrics, artifacts, and logs.

!!! tip "New to MLflow vs. the Streamlit dashboard?"
    See [Viewing Results](../get-started/view_the_results.md) first for when to use MLflow versus the [Streamlit dashboard](../streamlit-and-visualizations/index.md).

## :material-play-circle-outline: Opening the MLflow UI

With the Docker stack running, open <http://localhost:5005> in your browser.
The port follows `MLFLOW_PORT` (default `5005`).

Campaigns started inside `fuzz-app` log to this MLflow server automatically.
[`vexeed doctor`](cli.md#doctor) shows which tracking URI is active.

## :material-flask-outline: Experiments and run status

Every campaign type logs to its own MLflow **experiment**:

| Campaign | Experiment name |
|---|---|
| Data Parsing | `DataParsing` |
| Model Registration | `ModelRegistration` |
| Model Prediction | `Prediction` |
| Coverage-Guided Fuzzing | `Fuzzing` |
| Best-of-N Testing | `BestOfNJailbreaking` |

A run's status reflects where the campaign currently is:

| Status | Meaning |
|---|---|
| **Running** | The campaign process is still active. The run stays open in MLflow for the entire duration of the campaign, so metrics and artifacts already logged are visible before the campaign finishes. |
| **Finished** | The campaign completed its main loop (or single pass, for Prediction/Registration/Data Parsing) without an unhandled exception. |
| **Failed** | An unhandled exception occurred. The run is tagged with `error_type`, `error_message`, and (for fuzzing/Best-of-N) `failed_at_iteration`, and a `runtime_error_log.txt` artifact with the full traceback is attached. |

!!! info
    Because metrics and artifacts are written throughout the run rather than only at the end, you can open a **Running** run in MLflow to check on iteration progress, current coverage, and defects found so far, before the campaign finishes.

## :material-cog-outline: Parameters

The entire resolved campaign configuration — after `${VARIABLE}` expansion and defaulting, i.e. exactly what the campaign actually validated and ran with — is logged as MLflow **parameters**. Nested fields are flattened with a dot-separated key, and list entries get a stable numeric index:

```text
seed_pool.initial_pool_size          32
seed_pool.pool_batch_size            4
mutation_strategy.mutations.0.style  delete_word
mutation_strategy.mutations.1.style  swap_word
fitness_function.style               coverage_efficiency
```

This makes it possible to filter and compare many runs by any configuration value directly in MLflow's run-comparison view.

A few additional parameters are logged individually, outside the flattened spec:

- `registration_docker_image` — the container image used during registration.
- `<dataset>_input_artifact_<i>` — the resolved data-artifact identifier for each input query in `train_data`/`validation_data`/`test_data`.

!!! tip
    The exact same configuration is also stored in full as the `configuration/config.yml` artifact — useful for re-running or diffing a config file directly, rather than reading it back out of flattened parameters.

## :material-tag-outline: Tags

| Tag | Set by | Meaning |
|---|---|---|
| `generated_data_artifact` | Data Parsing | Full identifier of the data artifact this run produced. |
| `generated_model` | Model Registration | Full identifier of the model artifact this run produced. |
| `error_type` / `error_message` | Any campaign, on failure | Exception class name and a truncated message. |
| `failed_at_iteration` | Fuzzing, Best-of-N, on failure | The iteration number the campaign had reached when it failed. |
| `mlflow.note.content` | Various | A short human-readable description of the run's outcome (e.g. "Successfully registered model ..."), shown as the run description in the MLflow UI. |

## :material-chart-line: Metrics

Most metrics are logged with a `step` equal to the current iteration number, so MLflow renders them as a line chart over the course of the campaign, in the run's **Metrics** tab.

!!! info "Not every changing value becomes a metric"
    An MLflow metric must be a single scalar per step. Some values the fuzzing loop tracks are naturally *arrays* — for example, [`new`/`batch` coverage](../concepts/coverage_metrics.md#the-three-coverage-views) produces one value per batch selected in that iteration, and a single iteration can select several batches. Those values are written to the `coverage/coverage.csv` artifact instead of appearing as individual metrics — see [Artifacts](#artifacts) below.

### Coverage metrics

Metric names combine the coverage instance and `coverage_type`, e.g. `kMultisectionCoverage_20total` (style `k_multisection`, `k: 20`, `coverage_type: total`) or `NeuronActivationCoverage_0.1total` (style `neuron_activation`, `coverage_threshold: 0.1`, `coverage_type: total`).

Rule of thumb: a `coverage_type` reporting one aggregate value across the whole campaign so far (`total`, `totalWithBoundary`, `neuronBoundaryTotal`, ...) resolves to a scalar and appears here as a metric. A `coverage_type` reporting one value *per selected batch* within the current iteration (`new`, `batch`, `neuronBoundaryNew`, `neuronBoundaryBatch`, ...) does not — see the info box above. See [Coverage Metrics Explained](../concepts/coverage_metrics.md) for what each `coverage_type` and style actually measures.

| Metric | Meaning |
|---|---|
| `oracle_1_values` | Number of seeds in the current iteration's batch that triggered the oracle (i.e. new defects found this iteration). |

### Seed pool diversity metrics (only with `analytics: true`)

Backing the same data shown in [Seed Pool Analysis](../streamlit-and-visualizations/seed_pool_analysis.md#origin-dynamics); see [Pool updates](../campaigns/model_fuzzing.md#pool-updates) for enabling `analytics`.

| Metric | Meaning |
|---|---|
| `nr_div_resource_in_pool` | Number of distinct original resources currently represented in the pool. |
| `max_nr_of_org_resource_in_pool` | The highest number of pool slots traced back to a single original resource. |
| `max_prob_in_seedpool` / `min_prob_in_seedpool` | Highest / lowest current selection probability across all pool slots. |
| `tv_dist_seedpool_to_uniform` | Total variation distance between the pool's current selection-probability distribution and a uniform distribution — higher means selection is more concentrated on a few slots. |
| `max_value_org_seed_mutated` / `min_value_org_seed_mutated` | Highest / lowest fraction of all mutations attributable to a single original seed. |
| `tv_dist_org_seed_mutated_to_uniform` | Total variation distance of the *mutation* distribution (across original seeds) from uniform. |

### Mutation metrics

| Metric | Meaning |
|---|---|
| `failed_mutations_<i>_<ClassName>` | Number of failed attempts for the `i`-th configured mutation (each falls back to an identity backup mutation). One metric per configured mutation entry. |
| `failed_mutations_total` | Sum of `failed_mutations_<i>_<ClassName>` across every configured mutation. |
| `total_nr_of_reversed_mutations` | Count of mutations reversed by internal bookkeeping over the course of the run. |

### Post-run summary metrics

Logged once, during finalization, from the completed defect corpus and timing log — reflecting the final state even though the underlying data was written incrementally.

| Metric | Meaning |
|---|---|
| `nr_error_candidates_found` | Total number of rows in the defect corpus, i.e. total defects found. |
| `label_flips_per_iteration` | Number of defects found in each iteration (recomputed from the defect corpus; one point per iteration that produced at least one defect). |
| `avg_seconds_per_main_loop_iteration` | Average wall-clock time per main-loop iteration. |

### Registration and prediction metrics

| Metric | Campaign | Meaning |
|---|---|---|
| `accuracy`, `precision`, `recall`, `fscore` (or any other key) | Model Registration | Whatever numeric metrics the model's `setup()` returns, when `additional_parameters.evaluate: true`. See [Model Registration](../campaigns/model_registration.md#registration-results). |
| `num_inputs` | Model Prediction | Number of inputs the prediction request was run on. |

## :material-folder-multiple-outline: Artifacts

| Path | Contents | Present when |
|---|---|---|
| `configuration/config.yml` | The full resolved campaign configuration. | Always |
| `defectcorpus/defectcorpus.csv` | One row per defect, with original/current text, predictions, and mutation history. See [Defect storage](../architecture/fuzzing_loop.md#defect-storage). | Fuzzing, Best-of-N |
| `coverage/coverage.csv` | Every recorded coverage value, including the per-batch `new`/`batch` values not available as individual metrics (see above). | Fuzzing, Best-of-N, if `coverage_model` is configured |
| `mutation_errors/mutation_errors.json` | One JSON record per failed mutation attempt, with full context: settings, original text, and (for LLM mutations) the raw response. See [Mutation Catalog](../concepts/mutation_catalog.md#what-happens-when-a-mutation-fails). | Fuzzing, Best-of-N |
| `time/times.csv` | Timestamped log of major loop events (pre-loop start/end, each iteration, run end). | Always |
| `time/results.prof` | `cProfile` profiling output. | Only if `profile_code: true` |
| `input_space_coverage/seeds_sent_to_model.csv` | Every seed sent to the model each iteration, with its prediction confidence. | Fuzzing, Best-of-N |
| `seedpool/seeds_registry.csv`, `pool_snapshots.csv`, `iteration_events.csv` | Seed lineage and pool bookkeeping. | Fuzzing (reduced subset for Best-of-N) |
| `seedpool/fitness_probs.csv`, `fitness_vals.csv`, `mutation_counts.csv` | Per-slot fitness/selection history, powering [Seed Pool Analysis](../streamlit-and-visualizations/seed_pool_analysis.md). | Only with `analytics: true` |
| `logs/debug.log`, `warning.log`, `error.log` | The complete application log for this run, split by level (see [Logs](#logs) below). | Always |
| `logs/model.log` | Combined stdout/stderr captured live from the model container (see [Logs](#logs) below and [Container log capture](../architecture/host_container_communication.md#container-log-capture)). | Whenever a model container was started (Registration, Prediction, Fuzzing, Best-of-N) |
| `runtime_error_log.txt` | Exception type, message, and full traceback. | Only if the run failed |

!!! tip
    [SHAP explanation artifacts](../streamlit-and-visualizations/shap_explanations.md#precomputing-shap-artifacts) (`shap_values/`) are added separately by the `shapley.py` utility, not by the campaign itself.

## :material-text-box-outline: Logs

All log output produced during the run is uploaded to MLflow as artifacts under `logs/`:

- `debug.log` — every log record, at every level.
- `warning.log` — warning-level records only.
- `error.log` — error-level records only.
- `model.log` — combined stdout/stderr captured live from the model container, present whenever a campaign started one (Registration, Prediction, Fuzzing, Best-of-N). See [Container log capture](../architecture/host_container_communication.md#container-log-capture) for how this is streamed.

This is the same information that streams to the console while the campaign runs (filtered by `logging.console_level`), but complete and unfiltered — useful for diagnosing an issue after the fact without reproducing it with `--log-level DEBUG`.

## :material-map-marker-path: See also

- [Viewing Results](../get-started/view_the_results.md) — when to use MLflow versus the Streamlit dashboard.
- [The Fuzzing Loop](../architecture/fuzzing_loop.md) — where in the loop each piece of information originates.
- [Coverage Metrics Explained](../concepts/coverage_metrics.md) — what each coverage style and `coverage_type` measures.
- [Troubleshooting & FAQ](troubleshooting.md) — common MLflow-related issues.