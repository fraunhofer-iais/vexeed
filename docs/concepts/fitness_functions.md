---
icon: material/chart-line
---

# Fitness Functions Explained

A **fitness function** answers one question for every batch currently in the
seed pool: *how useful has this batch been, and how likely should it be to
get selected for mutation again?* This page explains the built-in fitness
functions in plain language. For where fitness fits into the fuzzing loop
mechanically, see
[Fitness update](../architecture/fuzzing_loop.md#fitness-update);
for inspecting fitness after a run, see
[Fitness and selection](../streamlit-and-visualizations/seed_pool_analysis.md#fitness-and-selection).

!!! info "Higher fitness → more likely to be selected"
    All fitness values are converted into a probability distribution over
    pool slots (`fitness_probabilities`). A batch with fitness 0 can still be
    selected occasionally; a batch with high fitness is simply *more likely*
    to be picked next, not guaranteed.

## :material-numeric-1-box-outline: `constant`

Every batch always has fitness `1`. This means seed selection is effectively
**uniform random** — every batch is equally likely to be picked regardless of
its history.

```yaml
fitness_function:
  style: constant
```

Use this when you want a simple, unbiased baseline — for example, to compare
against a coverage-driven run and see whether coverage guidance actually
helps for your model.

## :material-chart-line: `coverage`

Fitness comes directly from a single configured coverage signal (via the
required `ffCoverage` alias), scaled to a `[0, 1]` range using a rolling
window of recent coverage values.

```yaml
fitness_function:
  style: coverage
  nr_last_batch_for_scaling: 8
  new_batches_ff_strategy: mean
  step_until_equalized: 50   # optional
```

| Field | Effect |
|---|---|
| `nr_last_batch_for_scaling` | How many of the most recent raw coverage values are used to fit the min/max scaler. A smaller window makes scaling more sensitive to recent trends; a larger window smooths it out. |
| `step_until_equalized` | Optional. If set, a batch's fitness gradually drifts toward the pool's mean fitness the longer it goes *without* being re-selected — preventing a batch from indefinitely coasting on one old high-coverage result. |
| `new_batches_ff_strategy` | How a freshly mutated batch (with no evaluation history yet) gets its *initial* fitness — see [Assigning fitness to new batches](#assigning-fitness-to-new-batches) below. |

Intuition: a batch that recently produced a lot of *new* coverage gets a high
score; a batch that hasn't produced anything new in a while has that
advantage fade over time (if `step_until_equalized` is set).

## :material-chart-line-variant: `coverage_efficiency`

A more complete fitness function combining two signals: **average coverage
efficiency** and **seed-level diversity**.

```yaml
fitness_function:
  style: coverage_efficiency
  nr_last_batch_for_scaling: 8
  diversity_weight: 0.65
  new_batches_ff_strategy: mean
```

The fitness value is a weighted blend:

```text
fitness = (1 - diversity_weight) * average_coverage + diversity_weight * diversity
```

- **`average_coverage`** is the batch's *scaled* coverage, averaged over
  every time it has been selected and evaluated — not a running total, so a
  batch that was selected many times doesn't automatically dominate.
- **`diversity`** rewards batches whose seeds trace back to original inputs
  that are *rare* in the current pool (computed via an inverse-frequency
  score across the whole pool). This actively counteracts a small number of
  original seeds' descendants taking over the entire pool.
- **`diversity_weight`** (`0`–`1`) controls the balance. `0` behaves like
  pure coverage-based fitness; `1` ignores coverage entirely and only
  rewards origin diversity.

Intuition: `coverage` alone can let a handful of highly "productive" original
seeds dominate the pool, because their descendants keep winning selection.
`coverage_efficiency`'s diversity term actively fights that by giving
under-represented original seeds a boost — usually the better default choice
for a long-running campaign. This is the fitness function used by both
bundled example configs (`configs/IMDB_Distilbert.yml` and
`configs/IMDB_LSTM.yml`).

!!! warning
    Both `coverage` and `coverage_efficiency` require a coverage entry in
    `coverage_model` with an `alias`. Without it, the campaign
    fails with a configuration error.

## :material-target: `best_of_n_fitness`

Used internally by [Best-of-N Testing](../campaigns/best_of_n.md) — not
something you select explicitly in YAML. Fitness is binary: `0` for an
unsolved batch (no candidate has triggered the oracle yet), `1` for a solved
one. Solved batches are simply excluded from future selection; there is no
coverage or diversity weighting involved.

## :material-baby-carriage: Assigning fitness to new batches

A batch that was just mutated and inserted into the pool has no evaluation
history yet, so its real fitness can't be computed. `new_batches_ff_strategy`
decides what temporary value it gets until it's selected and evaluated for
the first time:

| Strategy | Behaviour |
|---|---|
| `mean` | The new batch starts at the *average* fitness of the whole pool — neither favoured nor penalized. |
| `inherit` | The new batch starts at its *parent's* fitness, multiplied by `inheritance_weight`  |

```yaml
fitness_function:
  style: coverage_efficiency
  new_batches_ff_strategy: inherit
  inheritance_weight: 0.9
```

## :material-scale-balance: Choosing a fitness function

| Fitness function | When to use it |
|---|---|
| `constant` | Baseline comparisons; no coverage signal needed. |
| `coverage` | Simple coverage-driven search; fine for smaller pools where diversity collapse is less of a concern. |
| `coverage_efficiency` | Recommended default for most fuzzing campaigns — balances exploration with fairness across original seeds. |
| `best_of_n_fitness` | Automatic; only used by Best-of-N campaigns. |

## :material-puzzle-outline: Writing your own

If none of the built-ins fit your needs see
[Write a Custom Strategy](../tutorials/custom_strategy.md) and the
`fitness` registry entry in
[Strategy System and Extensions](../architecture/strategy_system.md#strategy-categories).

## :material-map-marker-path: See also

- [Coverage Metrics Explained](coverage_metrics.md) — what feeds into
  `ffCoverage`.
- [Seed Pool Analysis](../streamlit-and-visualizations/seed_pool_analysis.md#fitness-and-selection) —
  inspecting fitness trends after a run.
- [Model Fuzzing](../campaigns/model_fuzzing.md) — fitness function
  configuration in context.