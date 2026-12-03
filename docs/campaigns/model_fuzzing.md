---
icon: material/bug-outline
---

# Model Fuzzing

Model fuzzing is the tool's adaptive testing campaign.

It begins with correctly classified seed inputs and repeatedly creates mutated
descendants. The tool measures the model's internal behaviour, detects
prediction changes, and uses fitness values to decide which seed batches are
most useful to explore next.

The result is an evolving test population rather than a fixed collection of
examples. See [The Fuzzing Loop](../architecture/fuzzing_loop.md) for how each
iteration is executed internally.

!!! tip "New to these terms?"
    See [Core Concepts](../concepts/core.md) for a plain-language
    introduction to mutation, coverage, the seed pool, and metamorphic
    testing before working through the configuration below.

## :material-seed-outline: Initial seed pool

The seed pool is built from a configured input query and label query.

Before a candidate becomes a seed, the tool evaluates the original input.
Only correctly predicted inputs are retained for normal metamorphic fuzzing.

Each seed tracks its original resource, expected label, prediction state,
mutation counts, and bounded mutation history.

```yaml
seed_pool:
  initial_pool_size: 32
  pool_batch_size: 4
  max_pool_size: 64
  history_depth: 10
  nr_considered_for_removal: 8

  seed_initialization:
    modality: columnar
    random_seed: 20
    method:
      type: random
      balance_labels: false

  data_spec:
    input_data:
      type: sql
      value: |
        SELECT review FROM IMDB.development_set
    label_data:
      type: sql
      value: |
        SELECT sentiment FROM IMDB.development_set
```

!!! info
    `initial_pool_size` must be divisible by `pool_batch_size`. The pool is
    organized as batches because selection, mutation, coverage, and fitness are
    evaluated batch by batch.

!!! tip
    `seed_initialization.random_seed` controls only which inputs are drawn to
    populate the *initial* seed pool. It is independent of the campaign-wide
    `random_seed`, which governs mutation, coverage, and pool-replacement
    randomness during the run. It is optional and defaults to a seed derived
    from the current time when omitted.

## :material-refresh: Pre-loop initialization

Before mutation begins, the tool evaluates every initial seed without
changing it.

This establishes baseline predictions and initializes coverage metrics. It also
gives the fitness function the information needed to begin selecting batches
during the main loop.

## :material-dna: Mutation

Each selected seed receives one mutation. The probability-based mutation
engine samples from the configured [mutation
strategies](../architecture/strategy_system.md) according to their weights.

```yaml
mutation_strategy:
  style: probability_based
  parallelize: true
  mutations:

    - style: delete_word

      type: rule
      weight: 1

    - style: swap_word

      type: rule
      weight: 1

    - style: spelling_mistake

      type: rule
      weight: 1
```

Rule-based mutations perform local text changes. LLM-based mutations can rewrite
one complete sentence using a configured OpenAI-compatible endpoint. See the
[Mutation Catalog](../concepts/mutation_catalog.md) for every built-in
mutation, with before/after examples.

If a mutation fails, the tool records an identity backup mutation and
continues without changing that seed's resource.

## :material-chart-scatter-plot: Coverage and fitness

After a mutated batch is evaluated, its activations are passed to every
configured coverage metric.

Coverage can describe activated neurons, activation-range sections, or
activation-distribution divergence, and can be inspected afterward on the
[Model Coverages](../streamlit-and-visualizations/model_coverages.md) dashboard
page. The fitness function uses one configured coverage signal to prioritize
later seed selection. See
[Coverage Metrics Explained](../concepts/coverage_metrics.md) and
[Fitness Functions Explained](../concepts/fitness_functions.md) for what each
option intuitively does.

```yaml
fitness_function:
  style: coverage_efficiency
  nr_last_batch_for_scaling: 8
  diversity_weight: 0.65
  new_batches_ff_strategy: mean

coverage_model:

  - style: k_multisection

    coverage_type: new
    alias: ffCoverage
    k: 20
    initialization_data:
      batch_size: 128
      fraction_used: 1
      data:
        type: sql
        value: |
          SELECT review FROM IMDB.development_set
```

!!! warning
    The `coverage` and `coverage_efficiency` fitness functions require a
    coverage entry with the alias `ffCoverage`.

## :material-shield-alert-outline: Oracle and defect storage

The default metamorphic oracle compares the seed's expected label with the
prediction of its mutated input.

When they differ, the seed is stored in the defect corpus. The record includes
the original and current text, previous text, prediction probabilities, the
last mutation, mutation counts, and available history snapshots.

The active defective seed is replaced with a backup seed so that the exact
defect is not mutated again in later iterations.

!!! note
    A reported defect is a candidate for review. The tool records a
    violated metamorphic expectation; it does not decide whether the changed
    prediction is a confirmed product failure.

## :material-swap-horizontal: Pool updates

Mutated batches that do not become defects can be inserted back into the pool.

Empty slots are filled first. When the pool is full, the tool considers
the weakest batches as replacement candidates. Lower-fitness batches are more
likely to be replaced.

This lets the pool gradually move toward seed lineages that create useful
coverage or otherwise interesting behaviour.

!!! tip
    Set `analytics: true` on the campaign to inspect this behaviour later on
    the [Seed Pool Analysis](../streamlit-and-visualizations/seed_pool_analysis.md)
    dashboard page.

## :material-stop-circle-outline: Termination

A fuzzing campaign can use several termination criteria. The campaign stops
when any configured criterion is met.

```yaml
termination_criterion:

  - style: iteration_count_termination

    max_iterations: 20


  - style: over_mutation_termination

    max_mutations_per_seed: 15
```

Other available conditions include a runtime limit and a minimum number of
distinct original resources remaining in the pool.

!!! tip
    Combine an iteration limit with either diversity or over-mutation stopping
    rules to control cost while avoiding unproductive late-stage testing.

!!! tip "Full field reference"
    Every field shown above is also listed in the
    [Configuration Reference](../reference/configuration_reference.md#fuzzing).
    If something goes wrong, check
    [Troubleshooting & FAQ](../reference/troubleshooting.md) first.