---
icon: material/hand-heart-outline
title: Contributing
---

# Contributing to vexeed

This page is for people extending or maintaining the tool itself, rather
than only running campaigns against it. It gives a map of the codebase and
points to the rules that keep the fuzzing loop and strategy system
consistent.

## :material-source-pull: Workflow

- Larger changes: open an [issue](https://github.com/fraunhofer-iais/vexeed/issues)
  first. Small fixes can go straight to a pull request.
- Work on a branch and open a pull request against `main`; reference the issue
  with `Closes #123`.
- Run the [tests](#validating-changes) before opening the pull request.
- Pull requests need one approval and are squash-merged.

## :material-folder-outline: Repository layout

```text
src/vexeed/
├── app.py               # CLI entry point (vexeed command)
├── cli.py                # argparse sub-command scaffolding
├── discovery.py          # imports built-in + custom_strategies packages
├── registry.py           # the strategy registries themselves
├── campaigns/             # one module per campaign type (fuzzing, best_of_n, ...)
├── core/                  # seed, seed pool, mutation engine, iteration state, defect corpus
├── interfaces/            # abstract base classes for every strategy category
├── strategies/             # built-in strategy implementations, grouped by category
│   ├── mutation/           #   rule-based, LLM-based
│   ├── coverage/            #   neuron_activation, k_multisection, jensen_shannon
│   ├── fitness/              #   constant, coverage, coverage_efficiency, best_of_n
│   ├── oracle/                #   metamorphic
│   ├── seed_selection/         #   fitness_based, best_of_n
│   ├── seed_initializer/        #   columnar builder + initial selection strategies
│   ├── termination/              #   iteration_count, pool_diversity, over_mutation, runtime
│   ├── embeddings/                 #   SentenceTransformers, PCA, TSNE, UMAP
│   └── resources/                   #   ColumnarResource
├── infrastructure/         # Model, ContainerWrapper, GenAIClient, Dockerfile templates
├── store/                  # DataStore, OCIStore, ModelStore, SQL metadata
├── tasks/                  # in-container Flask services (predict.py, register.py)
└── utils/                  # logging, MLflow logging, caching, helpers

custom_strategies/          # project-specific strategies (not part of this repo)
docs/                       # this documentation site (built with zensical)
models/                     # example model implementations (DistilBERT, LSTM)
configs/                    # example campaign YAML files
```

`custom_strategies/` at the project root is discovered automatically at
startup, *after* the built-in `strategies/` package — see
[How discovery works](architecture/strategy_system.md#how-discovery-works).

## :material-puzzle-outline: Adding a new strategy

See [Write a Custom Strategy](tutorials/custom_strategy.md) for a full
tutorial, and
[Strategy System and Extensions](architecture/strategy_system.md) for the
underlying registry mechanism. In short: subclass the right interface, add a
nested `Spec` with a `Literal` discriminator, and decorate it with
`@registry.<category>.register("key")` — imported from `vexeed.registry`,
never a re-created registry module.

## :material-state-machine: Extending the fuzzing loop itself

If you're modifying `campaigns/fuzzing.py`, `campaigns/best_of_n.py`, or
`core/iteration_state.py` directly (rather than adding a pluggable
strategy), the required call order is strictly enforced by
`FuzzingIterationState`'s internal flags:

1. `update_batch()` before advancing the iteration number;
2. coverage updated only after the model has returned predictions;
3. oracle scores updated before replacing defects;
4. defects replaced before writing a batch into the pool;
5. writeback completion recorded before starting another main-loop batch.

See [Iteration State](architecture/iteration_state.md) for the full
rationale — the assertions are intentional and exist to fail fast on
ordering mistakes rather than silently corrupt pool or MLflow data.

## :material-test-tube: Validating changes

Run the unit test suite (fully offline: no Docker, MLflow, MinIO, Postgres or
LLM endpoint needed):

```bash
uv run --extra cpu pytest
```

`--extra cpu` selects the CPU-only PyTorch build, which is all the tests need
(use `cu126`, `cu129` or `cu130` for a CUDA build, see
[PyTorch wheel selection](get-started/configuration.md#pytorch-wheel-selection)).

Tests live in `tests/` and mirror the `src/vexeed/` layout (`core/`,
`interfaces/`, `strategies/`, `infrastructure/`, `utils/`).
`tests/test_config_schema.py` additionally validates every campaign file in
`configs/` against the campaign schema, so a broken example config fails CI.

```bash
vexeed validate configs/IMDB_Distilbert.yml
vexeed strategies
```

For a quick end-to-end smoke test after changing core campaign logic, run a
tiny fuzzing campaign with a low iteration count against the bundled IMDB
example (see [Running Your First Campaign](get-started/quickstart.md)) and
confirm the run finishes and the artifacts it produces
(`defectcorpus/`, `coverage/`, `seedpool/`) look sane in MLflow.

## :material-format-paint: Linting

The project uses `ruff`:

```bash
uv run ruff check .
```

Configuration lives in `pyproject.toml` under `[tool.ruff]`
(`line-length = 100`, rule sets `E`, `F`, `I`).

## :material-book-open-page-variant-outline: Building the documentation

Documentation is built with [Zensical](https://zensical.org) using the
configuration in `zensical.toml`. To preview locally:

```bash
uvx zensical serve
```

To run the same check as the documentation workflow, where warnings such as
broken links fail the build:

```bash
uvx zensical build --clean --strict
```

`uvx` runs the latest Zensical release in its own environment, the same
version the GitHub Pages workflow installs.

When adding a new page, remember to add it to the `nav` list in
`zensical.toml` — pages not listed there are unreachable from the site
navigation even if the file exists.

## :material-scale-balance: Style conventions used across these docs

- Every page starts with a Material icon in its front matter (`icon: material/...`).
- Section headers repeat that page's icon convention
  (`## :material-xyz: Heading`) for visual scanability in the sidebar.
- `!!! info` / `!!! tip` / `!!! warning` / `!!! danger` admonitions are used
  for asides — `warning` for things that will break a campaign,
  `tip` for optional but useful advice.
- Cross-links use relative paths and, where possible, deep-link to a
  specific heading anchor rather than just the top of a page. Anchors are
  the plain, kebab-cased heading text with the `:material-xxx:` icon
  shortcode and any backticks/bold markers stripped — e.g. a heading written
  as `## :material-dna: Creating child seeds` produces the anchor
  `#creating-child-seeds`, not `#material-dna-creating-child-seeds`.