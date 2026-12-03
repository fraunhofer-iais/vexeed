---
icon: material/bug-outline
---

# The Fuzzing Loop

The fuzzing loop turns a fixed set of valid seed inputs into an evolving test
population.

It repeatedly selects seed batches, creates mutated descendants, evaluates the
model, measures coverage, checks for unexpected prediction changes, and updates
the seed pool.

The loop has two phases: pre-loop initialization and the main testing loop.
This page focuses on internal mechanics; see
[Model Fuzzing](../campaigns/model_fuzzing.md) for the corresponding campaign
configuration.

## :material-play-circle-outline: Pre-loop initialization

Before the first mutation, every initial seed is evaluated without modification.

This step records baseline prediction information and initializes coverage
metrics. It also prepares initial fitness values so that the first main-loop
selection can be made.

For coverage methods that require reference bounds, such as k-multisection
coverage, initialization data is evaluated as needed during this phase.

The pre-loop uses negative iteration numbers internally so that its records can
be distinguished from mutation iterations.

## :material-selection-ellipse: Selecting seed batches

In a standard fuzzing campaign, the fitness-based selection strategy samples
batches according to the pool's normalized fitness probabilities.

Batches with stronger fitness are more likely to be selected, but lower-fitness
batches normally keep some probability of selection. This balances exploitation
of useful seed lineages with continued exploration.

The number of selected batches is controlled by
`seed_selection_strategy.nr_batches_per_it`.

```yaml
seed_selection_strategy:
  style: fitness_based
  nr_batches_per_it: 4
```

The pool batch size and selected-batch count determine the number of inputs
evaluated by the model during each fuzzing iteration.

## :material-dna: Creating child seeds

The mutation engine, configured through the campaign's `mutation_strategy`
block, receives the selected parent batches and creates a child for every
seed. For each seed it samples one configured [mutation
strategy](strategy_system.md) according to its weight and applies it.

The mutation engine itself is not part of the registry-based strategy system:
it is a fixed, built-in component. Only the individual mutations it samples
from (`rule`, `LLM`, or a custom type) are resolved through the `mutation`
registry.

Each child retains a copy of the parent lineage and adds the new resource and
mutation to its bounded history. The parent tracks that it has produced an
offspring.

Mutations can run sequentially or in parallel. Parallel execution is especially
useful for LLM-based mutations because requests are typically I/O-bound.

When a mutation fails, the tool creates an unchanged child with an
identity backup mutation. The campaign can therefore continue even if an
augmentation library or LLM request fails.

## :material-brain: Model evaluation

The current mutated batch is flattened into model input rows and sent to the
[container](host_container_communication.md).

The model returns a prediction and confidence probability for each seed.
Fuzzing campaigns also request activations so that coverage metrics can be
updated.

The tool writes this prediction information back into every child seed.
Each seed retains both its current prediction and the preceding prediction.

## :material-chart-scatter-plot: Coverage update

Every configured coverage instance receives the returned activations.

Coverage metrics maintain state across the campaign. They can report total
coverage across all observed inputs, coverage reached by the current batch, or
coverage that was newly reached by the current batch.

New coverage is particularly useful for fitness because it distinguishes an
input that explores new model behaviour from one that repeats known behaviour.

!!! info
    Several coverage configurations may share one underlying coverage instance.
    This allows the campaign to track, for example, both `new` and `total`
    views of the same metric without duplicating its internal state.

## :material-shield-alert-outline: Oracle evaluation

After predictions are written to the seeds, the [oracle](strategy_system.md)
evaluates the current batch.

The built-in metamorphic oracle returns a defect score when a seed's expected
label differs from its current prediction.

A defect score does not remove the original pool entry immediately. Instead,
the active mutated seed is stored in the defect corpus and replaced in the
current batch with a backup seed. This prevents further mutation of the exact
defect while preserving the original lineage in the pool.

## :material-chart-timeline-variant: Fitness update

The seed pool updates its fitness information after model evaluation.

During the pre-loop, the pool initializes batch information and fallback
fitness values. During the main loop, the fitness function records information
from the selected batches, such as scaled coverage values, selection counts, or
oracle results.

[Coverage-efficiency fitness](../campaigns/model_fuzzing.md) also recomputes a
diversity signal based on how frequently each original resource appears in the
current pool.

Newly inserted batches may not yet have enough history for direct fitness
calculation. The tool gives them a temporary backup value until they have
been selected and evaluated.

## :material-swap-horizontal: Pool replenishment

Standard fuzzing writes useful mutated batches back into the pool.

The pool first identifies weak replacement candidates. Empty slots are always
preferred. If more replacement candidates exist than needed, the tool
samples candidates with preference toward lower fitness values.

The following seed-pool settings control this behaviour:

```yaml
seed_pool:
  initial_pool_size: 32
  pool_batch_size: 4
  max_pool_size: 64
  nr_considered_for_removal: 8
```

`nr_considered_for_removal` must be at least as large as the number of batches
selected per iteration. Otherwise, some newly generated batches could not be
inserted into the pool.

!!! warning
    The tool validates that replacement capacity is sufficient before the
    campaign begins.

## :material-file-alert-outline: Defect storage

Every seed that triggers the oracle is appended to the defect corpus.

The stored record includes the original input, current input, prior input,
prediction data, last mutation, total mutation attempts, counts per mutation
type, and configured history snapshots.

This information supports later review of how the defect was reached.

## :material-stop-circle-outline: Termination checks

At the beginning of each main-loop cycle, the campaign checks all configured
termination criteria.

The campaign stops as soon as any criterion is satisfied. Common conditions are
a maximum iteration count, a maximum runtime, insufficient pool diversity, and
over-mutation of all remaining seeds.

The pool diversity condition tracks distinct original resources currently
represented in the pool. The over-mutation condition ignores identity backup
mutations and considers only semantic mutation attempts.

## :material-state-machine: Iteration state

The current iteration is managed by a dedicated state object, described in
detail in [Iteration State](iteration_state.md).

It tracks the current batch, pool indices, coverage values, oracle scores,
defect replacements, and pool writeback indices. Internal flags enforce the
required order of operations.

This prevents incomplete iteration data from being used accidentally. For
example, a batch cannot be replaced in the pool before its oracle result has
been recorded.

!!! tip
    When extending the fuzzing loop, preserve the state update order. The
    assertions in the iteration state are designed to expose ordering mistakes
    early rather than allowing silent inconsistency in pool or MLflow data.