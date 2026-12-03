---
icon: material/pool
---

# Seed Pool Analysis

The **Seed Pool** page provides detailed analytics for the evolving seed pool
used during coverage-guided fuzzing.

It helps analyse how seed batches are selected, mutated, retained, replaced,
and distributed across original resources.

![Seed Pool Analysis screenshot](../assets/streamlit/seedpool.jpg)

!!! tip "New to seed pools?"
    See [Core Concepts](../concepts/core.md#the-seed-pool-an-evolving-population)
    for the underlying idea before diving into these analytics tabs.

## :material-chart-box-outline: Availability

The Seed Pool Analysis page is available only when campaign analytics are
enabled in the fuzzing configuration:

```yaml
fuzzing:

  - analytics: true

```

When analytics are enabled, the campaign records seed-pool artifacts in MLflow:

```text
seedpool/
├── seeds_registry.csv
├── pool_snapshots.csv
├── iteration_events.csv
├── mutation_counts.csv
├── fitness_vals.csv
└── fitness_probs.csv
```

!!! warning
    If `analytics: false`, the campaign does not create the `seedpool/`
    artifacts required by this page. As a result, Seed Pool Analysis cannot
    display data for that run.

!!! note
    This page is primarily intended for coverage-guided fuzzing campaigns with
    a mutable seed pool. Best-of-N testing uses a fixed pool and does not have
    the same replenishment and replacement behaviour.

## :material-table-large: Pool Timeline

The **Pool Timeline** tab visualises pool state across campaign iterations.

- Columns represent iterations.
- Rows represent pool slots.
- In seed mode, each batch position is displayed separately.
- Diamond markers identify slots associated with oracle label changes.

Use **Batch mode** for one cell per pool slot. Use **Seed mode** to inspect
individual seed positions inside every slot.

The timeline supports several colour encodings.

| Colour mode | Meaning |
|---|---|
| `origin_number` | Original resource lineage represented in the slot. |
| `display_id` | Individual seed identifier; frequent changes indicate turnover. |
| `mutation_count` | Mutation depth of the seed lineage. |
| `label` | Seed label, when available. |
| `created_iteration` | Iteration in which the seed was created. |
| `slot_age` | Consecutive iterations in which the slot retained its primary seed. |
| `activity` | Whether a slot was selected, replaced, both, or idle. |
| `label_change` | Whether the slot was linked to an oracle-detected defect. |
| `fitness_val` | Raw fitness value. |
| `fitness_norm` | Per-iteration normalized fitness value. |
| `fitness_prob` | Selection probability computed from fitness. |

!!! tip
    Compare `origin_number`, `slot_age`, and `fitness_val` to distinguish
    stable high-fitness seed lineages from exploratory high-turnover slots.

## :material-swap-horizontal: Slot Dynamics

The **Slot Dynamics** tab measures replacement and survival behaviour.

It includes:

- total replacements per pool slot;
- mean, minimum, and maximum seed tenure;
- the number of slots that were never replaced; and
- the distribution of seed lifetimes.

High turnover can indicate active exploration. Long-lived seeds can represent
high-fitness lineages preserved by selection and replacement policies.

## :material-family-tree: Origin Dynamics

The **Origin Dynamics** tab tracks the representation of original resources in
the seed pool.

It displays:

- distinct origins in the pool over time;
- the maximum origin fraction;
- origin composition over time; and
- the Gini coefficient of origin distribution.

| Pattern | Possible interpretation |
|---|---|
| Many origins remain active | The pool retains exploration diversity. |
| One origin dominates | The campaign may be converging prematurely. |
| Rising origin-distribution Gini | Pool composition becomes increasingly concentrated. |
| Sharp diversity decrease | Descendants of only a few originals remain in the pool. |

!!! warning
    Convergence is not automatically undesirable. Interpret diversity together
    with coverage growth, defect yield, and fitness behaviour.

## :material-arm-flex-outline: Fitness and selection

The **Fitness & Selection** tab explains how the campaign ranks and selects
pool slots. See [Fitness Functions Explained](../concepts/fitness_functions.md)
for what drives the values shown here.

It includes:

- fitness distribution over time;
- mean and median fitness trends;
- per-slot fitness trajectories;
- complete origin-turnover markers;
- selection-probability Gini coefficients;
- selection-probability entropy; and
- correlation between slot age and fitness.

A high selection Gini coefficient or low selection entropy means selection
probability is concentrated on relatively few slots. This indicates stronger
exploitation.

A positive correlation between slot age and fitness suggests that older slots
tend to remain fit. A negative correlation can indicate that newer mutants
outperform incumbents.

## :material-dna: Mutation Analysis

The **Mutation Analysis** tab evaluates mutation-operator activity and
apparent defect yield. See the [Mutation Catalog](../concepts/mutation_catalog.md)
for what each operator listed here actually does.

It displays:

- mutation frequency;
- the rate of `IdentityBackup` mutations;
- raw label-change counts per mutation operator; and
- label-change rate per mutation operator.

`IdentityBackup` indicates that a mutation failed to create a usable modified
child and the tool retained an unchanged fallback child.

!!! info
    A large raw defect count does not necessarily mean that an operator is more
    effective. Compare raw counts with label-change rates, which account for
    the number of times each operator was applied.