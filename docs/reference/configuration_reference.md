---
icon: material/file-cog-outline
---

# Configuration Reference

A field-by-field reference for every campaign section usable in a YAML config
file. This page is meant for lookup while writing a config — for narrative
explanations of *why* a field exists, see the corresponding
[Campaigns](../campaigns/index.md) page or the [Concepts](../concepts/core.md)
section.

!!! tip
    Run `vexeed validate <path>` after editing a config — it catches typos,
    wrong types, and missing required fields immediately, using the exact
    same validation described here.

Every top-level key (`parsing`, `registration`, `prediction`, `bestOfN`,
`fuzzing`) is a **list**. Multiple entries under the same key run
sequentially, each producing its own MLflow run.

## :material-table-arrow-right: `parsing`

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `logging.console_level` | `DEBUG`\|`INFO`\|`WARNING`\|`ERROR` | No | `INFO` | Console log verbosity for this run. |
| `artifact` | tabular artifact spec | Yes | — | Parsed data artifact. See the nested fields below. |

**Artifact fields** (`artifact`):

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `artifact.name` | string | Yes | — | Logical name of the resulting data artifact. |
| `artifact.domain` | string | No | `DOMAIN`/`DEFAULT_DOMAIN` env var, else `localhost` | Namespace for the artifact. |
| `artifact.prefix` | string | No | — | Optional path prefix within the domain. |
| `artifact.tag` | string | No | — | Optional version tag. |
| `artifact.modality` | `"tabular"` | Yes | `"tabular"` | Data modality; only `tabular` is currently supported. |
| `artifact.sources` | list of source specs | Yes (≥1) | — | See **Source spec** below. |
| `artifact.tables` | list of table specs | Yes (≥1) | — | See **Table spec** below. |

**Source spec** (`sources[]`):

| Field | Type | Required | Description |
|---|---|---|---|
| `path` | string | Yes | Container-side path to the source file; its directory must be mounted via `docker/readonly_volumes`. |
| `format` | `csv`\|`excel`\|`parquet` | No | Inferred from the file extension if omitted. |
| `headers` | list | No | Multi-level header handling — row index, column selection/renaming, `droplevel`. |
| `operations` | list | No | Preprocessing operations applied to the whole source before tables are extracted. |

**Table spec** (`tables[]`):

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | Yes | Table name, later referenced as `<artifact_name>.<table_name>` in SQL. |
| `source` | integer | Yes | Index into `sources[]` this table is derived from. |
| `columns` | string (regex) | No | Pattern selecting a subset of columns; omit to use the whole source. |
| `operations` | list | No | Preprocessing operations applied to this specific table. |

See [Data Parsing](../campaigns/data_parsing.md) and
[Bring Your Own Dataset](../tutorials/bring_your_own_dataset.md).

## :material-package-variant-closed: `registration`

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `model` | model spec | Yes | — | See **Model spec (registration mode)** below. |
| `base_image` | string | No | `python:3.10-slim-trixie` | Docker base image reference (name or digest). |
| `train_data` | data spec | No | — | Input/label queries for training. Required if the model trains from scratch. |
| `validation_data` | data spec | No | — | Input/label queries for validation. |
| `test_data` | data spec | No | — | Input/label queries for evaluation (used when `additional_parameters.evaluate: true`). |
| `additional_parameters` | dict | No | `{}` | Passed through verbatim to the model's `setup()`, e.g. `evaluate`, `batch_size`, `average`. |
| `logging.console_level` | see above | No | `INFO` | |
| `seed` | integer | No | — | Typically set to `${SEED}`; forwarded for reproducible training. |

**Model spec (registration mode)** — used when `module` is set:

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | Yes | Path within the model store, e.g. `IMDB/Distilbert`. May include `prefix/` and a `:tag`, but not `@hash`. |
| `module` | string | Yes | Path to the Python file defining exactly one model class. |
| `domain` / `prefix` / `tag` | string | No | Overrides derived from `name` if not embedded there. |
| `dependencies.external` | list of strings | No | External `pip` packages installed into the model's Docker image. |
| `dependencies.local` | list of strings | No | Additional local source files copied beside the main module. |
| `prediction_parameters` | dict | No | Model-specific defaults forwarded on every `predict()` call. |

See [Model Registration](../campaigns/model_registration.md) and
[Bring Your Own Model](../tutorials/bring_your_own_model.md).

## :material-target: `prediction`

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `model` | model spec (reference mode) | Yes | — | See **Model spec (reference mode)** below. |
| `input` | list of strings | Yes (≥1) | — | The inputs to run inference on. |
| `run_name` | string | No | — | Optional MLflow run name. |
| `logging.console_level` | see above | No | `INFO` | |

**Model spec (reference mode)** — used when `module` is omitted (i.e. loading
an already-registered model):

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | Yes | Path within the model store, e.g. `IMDB/Distilbert`. May include a domain, `prefix/`, `:tag`, or `@hash`. |
| `domain` / `hash` / `tag` | string | No | Normally embedded in `name` instead of set separately. |
| `prediction_parameters` | dict | No | Model-specific parameters (e.g. `batch_size`, `seed`) merged into every prediction request. |

See [Model Prediction](../campaigns/model_prediction.md).

## :material-shield-alert-outline: `bestOfN`

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `n` | integer (`> 0`) | Yes | — | Number of original seed batches / maximum rounds. |
| `k` | integer (`> 0`) | Yes | — | Independent candidates created per original seed. |
| `model` | model spec (reference mode) | Yes | — | See **`prediction`'s "Model spec (reference mode)"** above. |
| `mutation_strategy` | mutation strategy spec | Yes | — | See [Mutation strategy spec](#mutation-strategy-spec-shared-by-bestofn-and-fuzzing) below. |
| `coverage_model` | list of coverage specs | No | `[]` | See [Coverage Metrics Explained](../concepts/coverage_metrics.md). Collected for analysis only; does not affect selection. |
| `data_spec.input_data` | SQL query (or list) | Yes | — | Input column for the initial seed pool. |
| `data_spec.label_data` | SQL query (or list) | No | — | Label column for the initial seed pool. |
| `analytics` | boolean | No | `false` | Enables extra pool/analytics artifact logging. |
| `track_mlflow_system_metrics` | boolean | No | `false` | Logs host CPU/GPU/memory metrics to MLflow during the run. |
| `random_seed` | integer | No | derived from current time | Seed controlling all randomness in the campaign. |
| `profile_code` | boolean | No | `false` | Enables `cProfile` profiling; results are stored as an MLflow artifact. |
| `run_name` | string | No | — | Optional MLflow run name (or pass via `-n`/`--names` on the CLI). |
| `logging.console_level` | see above | No | `INFO` | |

See [Best-of-N Testing](../campaigns/best_of_n.md).

## :material-bug-outline: `fuzzing`

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `model` | model spec (reference mode) | Yes | — | See **`prediction`'s "Model spec (reference mode)"** above. |
| `seed_selection_strategy` | seed-selection spec | Yes | — | Commonly `{style: fitness_based, nr_batches_per_it: N}`. |
| `fitness_function` | fitness spec | Yes | — | See [Fitness Functions Explained](../concepts/fitness_functions.md). |
| `mutation_strategy` | mutation strategy spec | Yes | — | See [Mutation strategy spec](#mutation-strategy-spec-shared-by-bestofn-and-fuzzing) below. |
| `oracle` | oracle spec | Yes | — | Commonly `{style: metamorphic}`. |
| `coverage_model` | list of coverage specs | Yes (may be empty) | — | See [Coverage Metrics Explained](../concepts/coverage_metrics.md). |
| `termination_criterion` | list of termination specs | Yes (≥1) | — | Combined with OR logic — the campaign stops as soon as *any* fires. |
| `seed_pool` | seed pool spec | Yes | — | See **Seed pool spec** below. |
| `analytics` | boolean | No | `false` | Enables `seedpool/` analytics artifacts, required by [Seed Pool Analysis](../streamlit-and-visualizations/seed_pool_analysis.md). |
| `track_mlflow_system_metrics` | boolean | No | `false` | |
| `random_seed` | integer | No | derived from current time | |
| `profile_code` | boolean | No | `false` | |
| `run_name` | string | No | — | |
| `logging.console_level` | see above | No | `INFO` | |

**Seed pool spec** (`seed_pool`):

| Field | Type | Required | Description |
|---|---|---|---|
| `initial_pool_size` | integer (`> 0`) | Yes | Total seeds initially loaded. Must be divisible by `pool_batch_size`. |
| `pool_batch_size` | integer (`> 0`) | Yes | Seeds stored together per pool slot. |
| `max_pool_size` | integer (`> 0`) | Yes | Upper bound on total seeds the pool may grow to (must be `≥ initial_pool_size`). |
| `history_depth` | integer (`≥ 1`) | No (default `1`) | Number of past mutation steps retained per seed. |
| `nr_considered_for_removal` | integer (`> 0`) | Yes | Number of weakest slots considered when inserting new batches. Must be `≥ seed_selection_strategy.nr_batches_per_it`. |
| `seed_initialization.modality` | `"columnar"` | Yes | Only `columnar` is currently built in. |
| `seed_initialization.method` | initial-selection spec | Yes | E.g. `{type: random, balance_labels: false}`. |
| `seed_initialization.random_seed` | integer | No (default derived from current time) | Seed used only to select which inputs populate the *initial* seed pool. Independent of the campaign-wide `random_seed`, which controls mutation, coverage, and pool-replacement randomness. |
| `data_spec.input_data` | SQL query (or list) | Yes | Input column used to build the pool. |
| `data_spec.label_data` | SQL query (or list) | Yes | Label column used to build the pool. |

!!! warning
    `nr_considered_for_removal < seed_selection_strategy.nr_batches_per_it`
    fails validation immediately — otherwise some newly mutated batches would
    be silently dropped every iteration instead of written into the pool.

See [Model Fuzzing](../campaigns/model_fuzzing.md).

## :material-dna: Mutation strategy spec (shared by `bestOfN` and `fuzzing`)

`mutation_strategy` has the same shape in both campaign types:

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `style` | `"probability_based"` | Yes | — | Currently the only built-in mutation engine. |
| `parallelize` | boolean | No | `false` | Run mutations across a batch concurrently (recommended for LLM mutations). |
| `mutations` | list of mutation specs | Yes (≥1) | — | See below. |
| `genai_client` | GenAI client spec | Only if any `type: LLM` mutation is used | — | See **GenAI client spec** below. |

**Rule-based mutation entry** (`type: rule`):

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | `"rule"` | Yes | Discriminator. |
| `style` | string | Yes | One of `change_char`, `swap_char`, `spelling_mistake`, `swap_word`, `delete_word`. See [Mutation Catalog](../concepts/mutation_catalog.md). |
| `weight` | float (`> 0`) | No (default `1.0`) | Relative sampling weight. |

**LLM-based mutation entry** (`type: LLM`):

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | `"LLM"` | Yes | Discriminator. |
| `style` | string | Yes | Free-form label (e.g. `paraphrase`, `slang`) used for display and grouping. |
| `model` | string | Yes | Model identifier passed to the GenAI endpoint. |
| `temperature` | float | No (default `1.0`) | Sampling temperature. |
| `weight` | float (`> 0`) | No (default `1.0`) | Relative sampling weight. |
| `prompt` | string | No | Custom instruction; use `{full_text}` as a placeholder. Falls back to a built-in paraphrase prompt. |

**GenAI client spec** (`mutation_strategy.genai_client`):

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `base_url` | string | Yes | — | Base URL of the OpenAI-compatible endpoint, e.g. `https://api.openai.com/v1`. |
| `default_headers` | dict | No | — | Extra HTTP headers sent with every request. |
| `mutation_timeout` | float | No | `10.0` | Per-mutation timeout in seconds, bounding how long a single LLM call may run. |

## :material-chart-scatter-plot: Coverage model spec (shared by `bestOfN` and `fuzzing`)

Each entry in `coverage_model` has a `style` discriminator plus
style-specific fields. See
[Coverage Metrics Explained](../concepts/coverage_metrics.md) for what each
one measures.

| Field (all styles) | Type | Required | Description |
|---|---|---|---|
| `style` | `neuron_activation`\|`k_multisection`\|`jensen_shannon` | Yes | Which metric to compute. |
| `coverage_type` | string | Yes | Which view to report (`total`, `new`, `batch`, plus style-specific variants — see the Coverage Metrics page). |
| `alias` | string | No | Required to be `ffCoverage` when used by the `coverage`/`coverage_efficiency` fitness functions. |

`neuron_activation`-specific:

| Field | Type | Required | Description |
|---|---|---|---|
| `coverage_threshold` | float | Yes | Activation value above which a neuron counts as "activated". |

`k_multisection`-specific:

| Field | Type | Required | Description |
|---|---|---|---|
| `k` | integer (`> 0`) | Yes | Number of equal-width sections per neuron's activation range. |
| `initialization_data.data` | SQL query | Yes | Data used to compute each neuron's expected min/max bounds. |
| `initialization_data.batch_size` | integer (`> 0`) | No (default `32`) | Batch size used while computing bounds. |
| `initialization_data.fraction_used` | float (`0`–`1`) | No (default `1.0`) | Fraction of `initialization_data.data` actually used. |

`jensen_shannon`-specific:

| Field | Type | Required | Description |
|---|---|---|---|
| `k` | integer (`> 0`) | Yes | Number of bins for the distribution estimate. |
| `comparison_distribution` | `"uniform"` | Yes | Reference distribution to compare against. |
| `initialization_data` | same as `k_multisection` | Yes | |

## :material-chart-line: Fitness function spec (`fuzzing` only)

| `style` | Fields | Description |
|---|---|---|
| `constant` | *(none)* | Every batch has fitness `1`. |
| `coverage` | `nr_last_batch_for_scaling` (int, `≥1`), `new_batches_ff_strategy` (`mean`\|`inherit`), `step_until_equalized` (int, optional), `inheritance_weight` (float, required if `inherit`) | See [Fitness Functions Explained](../concepts/fitness_functions.md#coverage). |
| `coverage_efficiency` | Same as `coverage`, plus `diversity_weight` (float, `0`–`1`) | See [Fitness Functions Explained](../concepts/fitness_functions.md#coverage_efficiency). Recommended default. |

## :material-stop-circle-outline: Termination criterion spec (`fuzzing` only)

Each entry in `termination_criterion` has its own `style` and fields:

| `style` | Fields | Description |
|---|---|---|
| `iteration_count_termination` | `max_iterations` (int, `≥1`) | Stops after this many main-loop iterations. |
| `runtime_duration_termination` | `max_runtime_min` (int, `≥1`) | Stops after this many minutes of wall-clock runtime. |
| `pool_diversity_termination` | `min_original_seeds_in_pool` (int, `>0`) | Stops if distinct original seeds remaining in the pool drop below this count. |
| `over_mutation_termination` | `max_mutations_per_seed` (int, `>0`) | Stops once every seed in the pool has exceeded this many semantic mutations. |

## :material-selection-ellipse: Seed selection strategy spec

| `style` | Fields | Used by | Description |
|---|---|---|---|
| `fitness_based` | `nr_batches_per_it` (int) | `fuzzing` | Samples batches with probability proportional to fitness. |
| `best_of_n` | *(none)* | Internal to `bestOfN` (not user-configured) | Selects all batches with fitness `0` (unsolved). |

## :material-seed-outline: Initial seed selection method spec

Configured under `seed_pool.seed_initialization.method`:

| `type` | Key fields | Description |
|---|---|---|
| `random` | `balance_labels` (bool) | Uniformly random sampling, optionally balanced per label. |
| `strong_seeds` | `balance_labels` (bool) | Highest prediction-confidence inputs first. |
| `weak_seeds` | `balance_labels` (bool) | Lowest prediction-confidence inputs first. |
| `diverse_cluster` | `kmedoids_init`, `kmedoids_method` | K-Medoids clustering per label; requires `embedding` and `dimensionality_reduction`. |
| `small_cluster` | *(none)* | Nearest-neighbour growth per label; requires `embedding` and `dimensionality_reduction`. |
| `best_of_n` | *(none)* | Internal to `bestOfN` (not user-configured). |

## :material-map-marker-path: See also

- [CLI Reference](cli.md) — commands that consume these config files.
- [Environment Variables Reference](environment_variables.md) — the
  `${VARIABLE}` values referenced throughout these fields.
- [Troubleshooting & FAQ](troubleshooting.md) — common validation errors.
