---
icon: material/rocket-launch-outline
---

# Running Your First Campaign

This page walks through a complete, end-to-end example using the bundled
`configs/IMDB_Distilbert.yml` configuration: parsing a dataset, registering a
model, sanity-checking it, and running your first fuzzing campaign.

!!! info "Before you start"
    Make sure you've completed [Installation](installation.md) and
    [Configuration](configuration.md), and that `vexeed doctor` reports a
    healthy environment. Run the commands on this page in the terminal of the
    VS Code session attached to the `fuzz-app` container. If any term below is unfamiliar, check the
    [Glossary](../concepts/glossary.md) or read
    [Core Concepts](../concepts/core.md) first.

## :material-format-list-checks: Overview of the steps

| Step | Command | Purpose |
|---|---|---|
| 0 | `vexeed validate` | Check the YAML config without touching Docker/MLflow. |
| 1 | `vexeed strategies` | (Optional) List everything usable in YAML. |
| 2 | `vexeed parse` | Load the dataset into the data store. |
| 3 | `vexeed register` | Train/evaluate and store the model. |
| 4 | `vexeed predict` | Sanity-check the registered model. |
| 5 | `vexeed fuzzing` | Run a coverage-guided fuzzing campaign. |
| 6 | `vexeed best-of-n` | (Optional) Run a Best-of-N attack instead. |

!!! tip
    Every command and flag used on this page is also listed in the
    [CLI Reference](../reference/cli.md).

## :material-numeric-0-circle-outline: Validate the configuration

Before running anything expensive, validate the config file. This only
performs Pydantic validation — no Docker container or MLflow connection is
needed.

```bash
vexeed validate configs/IMDB_Distilbert.yml
```

```text
  [ OK ]  parsing[0]
  [ OK ]  registration[0]
  [ OK ]  prediction[0]
  [ OK ]  bestOfN[0]
  [ OK ]  fuzzing[0]

All sections valid.
```

!!! tip
    Run `validate` again any time you edit a config — it catches typos, wrong
    types, and missing required fields immediately.

## :material-format-list-bulleted: (Optional) Explore available strategies

Every mutation, oracle, coverage model, fitness function, termination
criterion, and seed-selection [strategy](../architecture/strategy_system.md)
usable in YAML is listed via:

```bash
vexeed strategies
```

Or filter to a single registry:

```bash
vexeed strategies mutation
```

```text
mutation  (discriminator: 'type')

  - LLM
  - rule
```

`LLM` and `rule` are the two mutation *implementations* selectable via
`mutation_strategy.mutations[].type`. Each one accepts its own `style` field
(e.g. `delete_word`, `swap_char`, `paraphrase`, `slang`, ...) to pick the
concrete transformation — see the
[Mutation Catalog](../concepts/mutation_catalog.md) for every built-in
`style` and what it actually does to a sentence.

!!! tip "Editor autocomplete for config files"
    Run `vexeed schema` to generate a JSON Schema covering the same
    campaign sections and strategies, then point a schema-aware YAML
    extension at it so your editor validates and autocompletes `configs/*.yml`
    as you type. See
    [Editor validation and autocomplete](configuration.md#editor-validation-and-autocomplete)
    for the one-time setup — note that this requires installing a specific
    kind of editor extension, not just running the command.

## :material-numeric-1-circle-outline: Parse the dataset

```bash
vexeed parse configs/IMDB_Distilbert.yml
```

This reads `IMDB.parquet` (via the path configured in
`parsing[].artifact.sources`)
and registers it as the table `IMDB.development_set` in the data store. Later
campaigns reference this table with SQL instead of a filesystem path — see
[Data Parsing](../campaigns/data_parsing.md).

## :material-numeric-2-circle-outline: Register the model

```bash
vexeed register configs/IMDB_Distilbert.yml
```

This builds (or reuses) a Docker image, trains/evaluates the DistilBERT model
inside a container using the `train_data`/`test_data` SQL queries from the
config, and stores the resulting model artifact as `IMDB/Distilbert`. See
[Model Registration](../campaigns/model_registration.md) for the full
campaign reference.

!!! note "First run takes longer"
    The very first registration for a given model builds a fresh Docker
    image and downloads model weights. Subsequent registrations that don't
    change dependencies reuse the cached image.

To debug the code running inside the container (e.g. attach a debugger), add
`--debug`:

```bash
vexeed register configs/IMDB_Distilbert.yml --debug
```

## :material-numeric-3-circle-outline: Sanity-check with a prediction

```bash
vexeed predict configs/IMDB_Distilbert.yml
```

This loads the registered model and runs it on the two example inputs defined
under `prediction.input` in the config (`"good movie"`, `"bad movie"`), then
logs the resulting predictions to the console and to MLflow. See
[Model Prediction](../campaigns/model_prediction.md) for details.

## :material-numeric-4-circle-outline: Run your first fuzzing campaign

```bash
vexeed fuzzing configs/IMDB_Distilbert.yml -n my_first_run
```

This starts the coverage-guided fuzzing loop described in
[The Fuzzing Loop](../architecture/fuzzing_loop.md): it evaluates the initial
seed pool, then repeatedly mutates, evaluates, measures coverage, checks the
oracle, and updates the pool until a configured termination criterion is met.
Everything is logged to the `Fuzzing` MLflow experiment under the run name
`my_first_run`. See [Model Fuzzing](../campaigns/model_fuzzing.md) for every
available configuration option.

```bash
vexeed fuzzing configs/IMDB_Distilbert.yml
```

Multiple entries under the same top-level key run sequentially — pass one
`--names` value per entry if you have several `fuzzing` blocks in one file:

```bash
vexeed fuzzing configs/IMDB_Distilbert.yml -n run_a run_b
```

## :material-numeric-5-circle-outline: (Optional) Try Best-of-N instead

```bash
vexeed best-of-n configs/IMDB_Distilbert.yml -n my_first_bestofn_run
```

Best-of-N repeatedly attempts independent mutations against a fixed set of
original seeds until it finds a prediction change or exhausts its configured
number of rounds. See [Best-of-N Testing](../campaigns/best_of_n.md) for
details on when to prefer it over fuzzing.

## :material-tune: Useful global flags

These flags go **before** the sub-command name:

```bash
vexeed --log-level DEBUG --mlflow-uri http://localhost:5005 \
    fuzzing configs/IMDB_Distilbert.yml
```

| Flag | Effect |
|---|---|
| `--env-file PATH` | Use a different `.env` file for this run. |
| `--log-level {DEBUG,INFO,WARNING,ERROR}` | Overrides every campaign's console log level. |
| `--mlflow-uri URI` | Overrides the MLflow tracking URI for this run only. |

See the [CLI Reference](../reference/cli.md) for the complete flag list on
every sub-command.

!!! tip "Compare two models"
    Repeat steps 2–4 with `configs/IMDB_LSTM.yml` to compare a from-scratch
    LSTM model against the pretrained DistilBERT model on the same dataset and
    fuzzing setup.

!!! tip "Something went wrong?"
    Check [Troubleshooting & FAQ](../reference/troubleshooting.md) for common
    error messages and their causes.

!!! success "Next step"
    Continue to [Viewing Results](view_the_results.md) to inspect what your
    campaign just produced.
