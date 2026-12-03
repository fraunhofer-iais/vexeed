---
icon: material/lifebuoy
---

# Troubleshooting & FAQ

Common problems, organized by symptom. If your issue isn't listed here,
check `vexeed doctor` first, then the campaign's local logs and the
`runtime_error_log.txt` artifact attached to the failed MLflow run.

## :material-docker: Docker and containers

**"Model container can't find my dataset file / model source file"**
: The directory containing the file is not listed in
  `docker/readonly_volumes`. Containers only see directories
  explicitly mounted as read-only volumes. Add the parent directory (one
  path per line) and retry. See
  [Mounting datasets into containers](../get-started/configuration.md#mounting-datasets-into-containers).

**"Failed to start container" / GPU allocation error**
: The host automatically picks a single GPU for the model container — the
  one with the most free VRAM at that moment, detected via NVML — and falls
  back to running CPU-only if no GPU or the `nvidia` Docker runtime is
  available. See
  [GPU device allocation](../get-started/configuration.md#gpu-device-allocation).
  If a container still fails to start with a GPU-related error (e.g. the
  auto-selected GPU is fully occupied by another process, or the `nvidia`
  runtime is misconfigured), set `VEXEED_GPU_DEVICE_ID` to pin a specific
  GPU index, or check that the NVIDIA Container Toolkit is installed and
  configured correctly on the Docker host.

**A container from a previous run seems "stuck" or reused unexpectedly**
: Only **one** `vexeed` model container can run at a time — starting a new
  one automatically stops and replaces the previous one. This is expected; see
  [The model container](../architecture/index.md#the-model-container).

**Debug mode hangs indefinitely**
: This is intentional. In `--debug` mode, the container starts with
  `debugpy` and waits for a debugger to attach before running any model
  code — attach your debugger, or drop `--debug` if you didn't mean to
  enable it. See
  [Container readiness](../architecture/host_container_communication.md#container-readiness).

**"Multiple classes found in model_under_test" / "No class found in model_under_test"**
: The main model module must define **exactly one** class. Move helper
  classes into a separate file and declare it under `dependencies.local`.
  See [Local dependencies](../architecture/model_integration.md#local-dependencies).

## :material-chart-scatter-plot: Coverage

**"Activation-based coverage metrics cannot work when the model does not return usable activations"**
: Your model's `predict()` isn't returning real values under `activations`
  when `params["return_activations"]` is true — check
  [Activation shape](../architecture/model_integration.md#activation-shape).
  Prediction campaigns disable activations by default; only fuzzing/Best-of-N
  need them.

**Coverage values look identical every run, or coverage bounds seem stale**
: Coverage bound calculations (for `k_multisection` / `jensen_shannon`) are
  cached, keyed by model identity, input-data fingerprint, random seed, and
  batch size. If you change any of these, a new cache key is generated
  automatically — if you *expected* new bounds and didn't get them, verify
  the SQL query or referenced data artifact version actually changed. See
  [Dataset fingerprints and caches](../architecture/storage.md#dataset-fingerprints-and-caches).

**Model Coverages dashboard page shows no data**
: Confirm: (1) the correct run is loaded in Overview; (2) `coverage_model`
  was non-empty in that run's config; (3) the model actually returned
  activations. See
  [Missing coverage data](../streamlit-and-visualizations/model_coverages.md#missing-coverage-data).

## :material-dna: Mutations and LLM calls

**LLM mutations time out or fail intermittently**
: Set `mutation_strategy.genai_client.mutation_timeout` to a value that
  comfortably fits your endpoint's typical latency, and check
  `mutation_errors/mutation_errors.json` in the run's artifacts for the
  exact failure reason per attempt. Failed mutations don't stop the
  campaign — they're replaced with an identity backup mutation.

**"SpellingAug returned the original text unchanged"**
: This means no word in the input had a known entry in the misspelling
  dictionary — expected on short or unusual inputs. It's recorded as an
  `IdentityBackupMutation` and does not stop the campaign.

**A high count of `IdentityBackupMutation` in Mutation Analysis**
: This tracks failed/no-op mutation attempts. A high rate for one specific
  operator can indicate that operator is a poor fit for your input style
  (e.g. `spelling_mistake` on very short inputs, or an LLM mutation whose
  prompt regularly produces unparsable output). See
  [Mutation Analysis](../streamlit-and-visualizations/seed_pool_analysis.md#mutation-analysis).

## :material-shield-alert-outline: Defects and results

**"No potential defects found in this campaign."**
: The defect corpus is empty for that run — either the model was robust to
  every mutation tried, or the campaign didn't run long enough / with enough
  mutation diversity to trigger the oracle. This is not necessarily an
  error.

**Mutation history is cut off / can't see early mutation steps**
: `seed_pool.history_depth` controls how many past mutation steps are
  retained per seed. With `history_depth: 1` (the default), only the final
  mutation step survives. Increase it if you need to inspect longer chains
  in the [Seed Visualizer](../streamlit-and-visualizations/seed_visualizer.md#configuring-stored-history-depth).

**Seed Pool Analysis page is empty**
: That page requires `analytics: true` on the fuzzing campaign — it is not
  recorded by default. See
  [Availability](../streamlit-and-visualizations/seed_pool_analysis.md#availability).

## :material-cog-outline: Configuration errors

**"nr_considered_for_removal must be >= nr_batches_per_it"**
: `seed_pool.nr_considered_for_removal` must be at least as large as
  `seed_selection_strategy.nr_batches_per_it`, otherwise some newly mutated
  batches would be silently dropped instead of written into the pool. This
  is caught at validation time (`vexeed validate`) before the campaign runs.

**"initial_pool_size must be divisible by pool_batch_size"**
: The seed pool is organized into fixed-size batches; adjust one of the two
  values so the division is exact.

**"The fitness function cannot find the alias ffCoverage"**
: The `coverage` and `coverage_efficiency` fitness functions require a
  `coverage_model` entry with `alias: ffCoverage`. Add one — see
  [Fitness Functions Explained](../concepts/fitness_functions.md).

## :material-code-json: Editor validation and autocomplete

**My editor doesn't validate or autocomplete `configs/*.yml`, even after running `vexeed schema`**
: Generating the schema (`vexeed schema`) is necessary but not sufficient by
  itself. Your editor also needs a YAML extension capable of applying JSON
  Schema mappings — plain YAML syntax highlighting (including VS Code's
  built-in support) does not read `.schema.json` files on its own. For VS
  Code, install the
  [YAML extension by Red Hat](https://marketplace.visualstudio.com/items?itemName=redhat.vscode-yaml)
  and map it to `cache/vexeed-config.schema.json` in `.vscode/settings.json`.
  See
  [Editor validation and autocomplete](../get-started/configuration.md#editor-validation-and-autocomplete)
  for the exact steps.

**A newly added custom strategy doesn't show up in editor autocomplete**
: The schema file is a static snapshot taken at the moment `vexeed schema`
  was run. Re-run it after adding or changing a
  [custom strategy](../architecture/strategy_system.md#adding-custom-strategies)
  so the regenerated schema includes the new registry entry. This is
  unrelated to `vexeed validate`, which always reflects the current code
  regardless of when the schema was last generated.

## :material-puzzle-outline: Custom strategies

**My custom strategy doesn't show up in `vexeed strategies`**
: Checklist, in order:

    1. The module is inside `custom_strategies/` (with `__init__.py` at
       every level) and can be imported without error.
    2. It imports the registry as `from vexeed.registry import <category>` —
       not a separately created registry module.
    3. It's decorated with `@registry.<category>.register("your_key")`.
    4. It defines a valid nested `Spec` class if configuration validation is
       required.
    5. You restarted the process — strategy modules are imported once at
       startup, so edits require a restart to take effect.

See [Validating custom strategies](../architecture/strategy_system.md#validating-custom-strategies).

## :material-help-circle-outline: Environment and CLI

**`vexeed: command not found`**
: The virtual environment providing the console script isn't on your
  `PATH`. Either `source .venv/bin/activate` or prefix commands with
  `uv run vexeed ...`.

**A global flag seems to be ignored**
: Global flags (`--env-file`, `--log-level`, `--mlflow-uri`) must come
  **before** the sub-command name, e.g. `vexeed --log-level DEBUG fuzzing ...`,
  not after it. See [CLI Reference](cli.md).

**`vexeed doctor` reports missing settings**
: Missing *required* variables (currently `USERNAME` and Docker
  reachability) block campaigns from running. Missing *recommended*
  variables are reported but won't stop you — see
  [Environment Variables Reference](environment_variables.md).

## :material-map-marker-path: See also

- [Core Concepts](../concepts/core.md) — if an error message references a
  term you don't recognize, check the [Glossary](../concepts/glossary.md).
- [Architecture Overview](../architecture/index.md) — for a deeper
  understanding of failure handling and how errors are recorded to MLflow.
