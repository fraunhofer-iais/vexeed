---
icon: material/shield-alert-outline
---

# Best-of-N Testing

Best-of-N testing is a focused campaign for trying multiple mutations against a
fixed set of original inputs.

It selects a number of original seeds and creates several independent candidate
copies for each one. Every unsolved seed receives repeated mutation attempts
until the campaign reaches its configured number of rounds.

The campaign is useful when the goal is to discover whether a mutation can
cause a prediction change for each selected original input.

The name and general idea are related to [Best-of-N
Jailbreaking](https://arxiv.org/abs/2412.03556), which repeatedly samples
mutated candidates and stops when one meets its target condition. Vexeed's
Best-of-N campaign is a separate implementation for metamorphic model testing:
it uses configured mutations, a fixed seed pool, and its own oracle rather than
reproducing that paper's attack procedure.

!!! tip "New to these terms?"
    See [Core Concepts](../concepts/core.md) for why Best-of-N exists as a
    separate strategy from coverage-guided fuzzing, and the
    [Glossary](../concepts/glossary.md) for quick term lookups.

## :material-format-list-numbered: The meaning of `n` and `k`

The configuration uses two values:

- `n` is the number of original seed batches and the maximum number of rounds.
- `k` is the number of independent candidates created for every original seed.

```yaml
bestOfN:

  - n: 10

    k: 4
```

This creates ten original seed batches. Every batch contains four copies of the
same original seed, allowing four independent mutation attempts per round.

## :material-view-grid-outline: Fixed pool behaviour

Best-of-N uses a fixed pool.

Unlike standard fuzzing, it does not insert mutated descendants into the pool
and does not replace weak batches. Every row remains associated with its
original seed throughout the campaign.

A batch has one of two states:

- unsolved, when no candidate has triggered the oracle;
- solved, when at least one candidate has triggered the oracle.

Solved batches remain stored but are not selected again.

## :material-dna: Mutation attempts

All unsolved batches are selected in each round. Every candidate in those
batches is mutated independently using the configured mutation engine.

```yaml
mutation_strategy:
  style: probability_based
  parallelize: true
  mutations:

    - style: change_char

      type: rule
      weight: 1

    - style: swap_char

      type: rule
      weight: 1

    - style: spelling_mistake

      type: rule
      weight: 1
```

LLM-based mutations can also be used. When parallel execution is enabled,
ensure that the configured language-model endpoint can handle concurrent
requests. See the [Mutation Catalog](../concepts/mutation_catalog.md) for
every built-in mutation and what it does.

## :material-shield-alert-outline: Oracle results

After each mutation round, the metamorphic oracle compares every candidate's
prediction with its expected label.

If any candidate in a batch produces a different prediction, that batch becomes
solved. The triggering candidate is added to the
[defect corpus](../streamlit-and-visualizations/seed_visualizer.md).

The tool replaces the active triggering candidate with a backup seed so
that the recorded defect is not mutated again during the current campaign.

## :material-chart-scatter-plot: Coverage

Best-of-N can collect
[coverage metrics](../streamlit-and-visualizations/model_coverages.md),
including neuron activation and k-multisection coverage.

Coverage is useful for analysis, but it does not guide selection in this
campaign. Selection is determined only by whether a batch is still unsolved.

!!! info
    Best-of-N uses binary fitness internally. An unsolved batch has fitness
    zero; a solved batch has fitness one and is excluded from later selection.
    See [Fitness Functions Explained](../concepts/fitness_functions.md) for
    how this compares to the fitness functions used by fuzzing.

## :material-lightbulb-on-outline: Choosing between fuzzing and Best-of-N

Use Best-of-N when you want repeated, independent attempts to find a prediction
change for a fixed sample of original inputs.

Use [coverage-guided fuzzing](model_fuzzing.md) when you want the campaign to
adapt over time, replace less useful seeds, and prioritize lineages that
produce coverage or diverse behaviour.

!!! tip
    Best-of-N is often a useful first experiment when evaluating a new mutation
    strategy. It has fewer pool and fitness settings than full fuzzing.

!!! tip "Full field reference"
    Every field shown above is also listed in the
    [Configuration Reference](../reference/configuration_reference.md#bestofn).
