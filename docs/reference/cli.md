---
icon: material/console-line
---

# CLI Reference

Every `vexeed` sub-command operates on one YAML config file and executes one
or more campaigns defined in it. This page lists every command and flag; see
[Running Your First Campaign](../get-started/quickstart.md) for a guided
walkthrough.

!!! warning "Flag order matters"
    Global flags (below) must appear **before** the sub-command name.
    Sub-command-specific flags (e.g. `-n`, `-d`) must appear **after** it.

    ```bash
    vexeed --log-level DEBUG fuzzing configs/IMDB_Distilbert.yml -n my_run
    ```

## :material-tune: Global flags

These apply to whichever sub-command follows them.

| Flag | Default | Effect |
|---|---|---|
| `--env-file PATH` | `.env` | Use a different `.env` file for this invocation. |
| `--log-level {DEBUG,INFO,WARNING,ERROR}` | *(per-campaign `logging.console_level`)* | Overrides the console log level for every campaign run by this command. |
| `--mlflow-uri URI` | *(derived, see below)* | Overrides the MLflow tracking URI for this run only. |
| `--version` | — | Print the installed `vexeed` version and exit. |
| `-h`, `--help` | — | Print top-level help and exit. |

## :material-format-list-bulleted: Commands

| Command | Purpose |
|---|---|
| [`validate`](#validate) | Check a config file's structure without touching Docker or MLflow. |
| [`strategies`](#strategies) | List every registered strategy usable in YAML. |
| [`schema`](#schema) | Generate a JSON Schema for editor-side YAML validation/autocomplete. |
| [`parse`](#parse) | Load a dataset into the data store. |
| [`register`](#register) | Train/evaluate and store a model. |
| [`predict`](#predict) | Run a quick sanity-check prediction. |
| [`fuzzing`](#fuzzing) | Run a coverage-guided fuzzing campaign. |
| [`best-of-n`](#best-of-n) | Run a Best-of-N campaign. |
| [`doctor`](#doctor) | Check that the local environment is ready to run campaigns. |

Every campaign-running command accepts a single positional `path` argument:
the YAML config file to load.

### :material-check-circle-outline: `validate`

```bash
vexeed validate configs/IMDB_Distilbert.yml
```

Performs Pydantic validation of every campaign section found in the file
(`parsing`, `registration`, `prediction`, `bestOfN`, `fuzzing`) and prints
`[ OK ]` / `[FAIL]` per section, with field-level error messages on failure.
Exits with status `1` if any section fails. No Docker or MLflow connection is
required.

| Argument | Description |
|---|---|
| `path` | Path to the YAML config file. |

### :material-format-list-bulleted-type: `strategies`

```bash
vexeed strategies
vexeed strategies mutation
```

Lists every strategy key registered for a given category (or all categories,
if none is specified), together with its discriminator field.

| Argument | Description |
|---|---|
| `registry_name` (optional) | Restrict output to one registry, e.g. `mutation`, `oracle`, `coverage`, `fitness`, `termination`, `seed_selection`. |

### :material-code-json: `schema`

```bash
vexeed schema
```

Runs strategy discovery and generates a single JSON Schema describing every
campaign section (`parsing`, `registration`, `prediction`, `bestOfN`,
`fuzzing`) together with every currently registered
[strategy](../architecture/strategy_system.md) — mutations, oracles,
coverage metrics, fitness functions, termination criteria, seed-selection
strategies, and anything found under `custom_strategies/`. The schema is
written to:

```text
cache/vexeed-config.schema.json
```

Takes no arguments.

!!! info "This does not validate anything by itself"
    `vexeed schema` only *produces* a schema file. It does not check any
    config against it, and vexeed itself never reads this file at runtime —
    `vexeed validate` performs the actual Pydantic validation used when a
    campaign runs. The generated schema exists purely so an editor can offer
    live validation and autocomplete while you write a config.

!!! warning "An editor extension is required"
    Having the schema file is not enough on its own. Most editors — including
    VS Code's built-in YAML mode — do not apply JSON Schema validation or
    schema-driven autocomplete to `.yml` files unless a YAML extension that
    understands JSON Schema mappings is installed and configured to point at
    the file. See
    [Editor validation and autocomplete](../get-started/configuration.md#editor-validation-and-autocomplete)
    for the one-time setup, including which extension to install.

!!! tip
    Re-run `vexeed schema` after adding or changing a
    [custom strategy](../architecture/strategy_system.md#adding-custom-strategies)
    so the regenerated schema reflects the current set of registered
    strategies.

### :material-table-arrow-right: `parse`

```bash
vexeed parse configs/IMDB_Distilbert.yml
```

Runs every entry under the config's `parsing` section.

| Flag | Default | Description |
|---|---|---|
| `-m`, `--message` | — | Accepted for compatibility, but currently ignored. It is not stored as parse metadata. |

### :material-package-variant-closed: `register`

```bash
vexeed register configs/IMDB_Distilbert.yml
vexeed register configs/IMDB_Distilbert.yml --debug
```

Runs every entry under the config's `registration` section.

| Flag | Default | Description |
|---|---|---|
| `-d`, `--debug` | `false` | Start the registration container in debug mode (waits for a `debugpy` client to attach). |

### :material-target: `predict`

```bash
vexeed predict configs/IMDB_Distilbert.yml
```

Runs every entry under the config's `prediction` section.

| Flag | Default | Description |
|---|---|---|
| `-d`, `--debug` | `false` | Start the model container in debug mode. |

### :material-bug-outline: `fuzzing`

```bash
vexeed fuzzing configs/IMDB_Distilbert.yml -n my_first_run
vexeed fuzzing configs/IMDB_Distilbert.yml -n run_a run_b   # for two fuzzing entries
```

Runs every entry under the config's `fuzzing` section, sequentially.

| Flag | Default | Description |
|---|---|---|
| `-d`, `--debug` | `false` | Start the model container in debug mode. |
| `-n`, `--names` | — | One run name per `fuzzing` entry in the file, applied in order. |

### :material-shield-alert-outline: `best-of-n`

```bash
vexeed best-of-n configs/IMDB_Distilbert.yml -n my_first_bestofn_run
```

Runs every entry under the config's `bestOfN` section. The alias `best_of_n`
(underscore) is also accepted for backward compatibility.

| Flag | Default | Description |
|---|---|---|
| `-d`, `--debug` | `false` | Start the model container in debug mode. |
| `-n`, `--names` | — | One run name per `bestOfN` entry in the file, applied in order. |

### :material-stethoscope: `doctor`

```bash
vexeed doctor
```

Checks required/recommended environment variables, Docker daemon
reachability, and the resolved MLflow tracking URI. Exits with status `1` if
a *required* check fails (currently: `USERNAME` and Docker reachability).
Takes no arguments.

## :material-connection: How the MLflow tracking URI is resolved

For any campaign-running command, in priority order:

1. `--mlflow-uri` (highest priority);
2. `MLFLOW_TRACKING_URI` in the active `.env` file;
3. derived from `MLFLOW_HOST` + `MLFLOW_PORT` as `http://HOST:PORT`;
4. MLflow's own local default, if none of the above are set.

Run `vexeed doctor` to see which URI is currently active.

## :material-map-marker-path: See also

- [Configuration](../get-started/configuration.md) — `.env` and YAML variable
  expansion, plus setting up editor-side schema validation.
- [Configuration Reference](configuration_reference.md) — every YAML field,
  per campaign.
- [Running Your First Campaign](../get-started/quickstart.md) — these
  commands used in sequence.
