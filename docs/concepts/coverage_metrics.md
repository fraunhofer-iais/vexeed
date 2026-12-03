---
icon: material/chart-scatter-plot
---

# Coverage Metrics Explained

Coverage metrics turn a model's internal activations into a number (or an
array of numbers) that describes how much of its internal behaviour has been
explored so far. This page explains what each built-in metric intuitively
measures. For how coverage fits into the fuzzing loop mechanically, see
[The Fuzzing Loop](../architecture/fuzzing_loop.md#coverage-update);
for how it is displayed after a run, see
[Model Coverages](../streamlit-and-visualizations/model_coverages.md).

The metrics described here are inspired by research on neural-network testing,
but vexeed does not claim to reproduce any paper's implementation exactly.
For the original definitions and their experimental context, see
[DeepXplore](https://arxiv.org/abs/1705.06640) for neuron coverage and
[DeepGauge](https://arxiv.org/abs/1803.07519) for k-multisection coverage.

!!! info "Activations are required"
    Every coverage metric needs the model to return **activations** —
    intermediate values from its hidden layers — for each prediction. If a
    model can't provide these, activation-based coverage cannot be used for
    it. See [Model Integration](../architecture/model_integration.md#activation-shape).

## :material-view-grid-outline: The three coverage "views"

Almost every metric can report coverage in three different ways, selected
via `coverage_type`:

| `coverage_type` | Meaning |
|---|---|
| `total` | Cumulative coverage across *every* input evaluated so far in the campaign. Always non-decreasing. |
| `new` | How much *additional* coverage the current batch reached, beyond what was already known. Most useful for fitness functions, since it rewards exploring unfamiliar behaviour. |
| `batch` | Coverage achieved just by the current batch on its own, independent of history. |

You can configure the *same* underlying metric multiple times with different
`coverage_type` values — the tool reuses one shared instance internally (see
[Extending coverage](../architecture/strategy_system.md#extending-coverage)),
so tracking both `new` and `total` views costs nothing extra.

## :material-lightbulb-on-outline: Neuron Activation Coverage (`neuron_activation`)

The simplest metric. A neuron is considered "activated" for a given input if
its activation value is at or above a configured threshold. Coverage is the
fraction of all neurons (across all returned layers) that have been
activated by at least one input so far.

```yaml
coverage_model:

  - style: neuron_activation

    coverage_type: total
    coverage_threshold: 0.1

```

Intuition: think of each neuron as a light switch. `coverage_threshold`
decides how strongly a neuron has to fire to count as "on". Total coverage is
simply *the fraction of switches that have ever been turned on*.

For more information about the original neuron-coverage concept, read
[DeepXplore: Automated Whitebox Testing of Deep Learning
Systems](https://arxiv.org/abs/1705.06640). Vexeed uses a threshold-based
adaptation of the idea over the activations exposed by its model interface.

- **Higher threshold** → harder to activate a neuron → coverage grows more
  slowly and reflects only stronger activations.
- **Lower threshold** → most neurons activate quickly → coverage saturates
  early and becomes less informative over a long campaign.

## :material-view-module-outline: k-Multisection Coverage (`k_multisection`)

A more fine-grained metric. Instead of a single "on/off" threshold, each
neuron's activation range (learned from `initialization_data`) is divided
into `k` equal-width sections, plus two extra boundary sections for values
that fall below or above the observed range entirely. Coverage tracks *which
of these `k + 2` sections* each neuron has landed in across all evaluated
inputs.

```yaml
coverage_model:

  - style: k_multisection

    coverage_type: new
    k: 20
    alias: ffCoverage
    initialization_data:
      batch_size: 128
      fraction_used: 1
      data:
        type: sql
        value: |
          SELECT "review" FROM "IMDB"."development_set"

```

Intuition: instead of asking "did this neuron fire at all?", k-multisection
asks "*how* did this neuron fire, relative to its typical range?" — mildly
active, strongly active, or outside its normal range altogether. This
captures more nuance than a single threshold and is the metric most commonly
used to drive [fitness functions](fitness_functions.md), via the required
`ffCoverage` alias.

For more information about k-multisection neuron coverage, read
[DeepGauge: Multi-Granularity Testing Criteria for Deep Learning
Systems](https://arxiv.org/abs/1803.07519). Vexeed adapts the concept to its
own activation bounds, boundary buckets, and coverage bookkeeping.

Additional `coverage_type` values specific to this metric:

| `coverage_type` | Meaning |
|---|---|
| `neuronBoundaryTotal` / `neuronBoundaryNew` / `neuronBoundaryBatch` | Same three views, but restricted to only the two *boundary* sections — i.e. how often activations fall outside the range seen in `initialization_data` altogether. Useful for spotting genuinely unusual internal behaviour rather than normal in-range variation. |

!!! tip
    `initialization_data` is evaluated once at the start of the campaign to
    establish each neuron's expected min/max range. Bounds are cached (keyed
    by model, data, seed, and batch size) so repeated campaigns against the
    same model/data don't recompute them. See
    [Dataset fingerprints and caches](../architecture/storage.md#dataset-fingerprints-and-caches).

## :material-chart-bell-curve-cumulative: Jensen-Shannon Coverage (`jensen_shannon`)

Where the two metrics above ask "has this specific section/threshold been
visited?", Jensen-Shannon coverage asks a subtler question: "*how evenly* has
the activation space been explored, compared to a reference distribution?"

It buckets activations the same way as k-multisection, but instead of a
binary visited/not-visited flag, it accumulates *how many* inputs land in
each bucket, then measures the Jensen-Shannon divergence between that
observed distribution and a reference distribution (currently only
`uniform` is supported).

```yaml
coverage_model:

  - style: jensen_shannon

    coverage_type: total
    k: 20
    comparison_distribution: uniform
    initialization_data:
      batch_size: 128
      fraction_used: 1
      data:
        type: sql
        value: |
          SELECT "review" FROM "IMDB"."development_set"

```

Intuition: two campaigns could both have "visited" every bucket (100%
k-multisection coverage) while one explored buckets roughly evenly and the
other overwhelmingly landed in just a few. Jensen-Shannon divergence
distinguishes those cases — a *lower* divergence from `uniform` means
activity is more evenly spread across the activation space.

For more information about the Jensen-Shannon divergence, read
[Divergence Measures Based on the Shannon
Entropy](https://doi.org/10.1109/18.61115), which introduced this family of
divergence measures. Vexeed uses Jensen-Shannon divergence as a distributional
coverage signal over activation buckets; it is not an exact reproduction of
the paper's broader formulation.

`WithBoundary` variants (`totalWithBoundary`, `batchWithBoundary`) include
the two out-of-range boundary buckets in the comparison; the plain variants
exclude them.

## :material-scale-balance: Choosing between the three metrics

| Metric | Granularity | Good for | Cost |
|---|---|---|---|
| `neuron_activation` | Coarse (on/off per neuron) | Cheap, quick signal; good default for a first campaign | Lowest |
| `k_multisection` | Fine-grained (k+2 buckets per neuron) | Driving fitness functions (`ffCoverage`); distinguishing degrees of activation | Moderate |
| `jensen_shannon` | Distributional | Detecting uneven exploration, not just binary coverage | Highest |

It's common to combine several: e.g. `neuron_activation` and
`k_multisection` together, as in the bundled `configs/IMDB_Distilbert.yml`
and `configs/IMDB_LSTM.yml` examples.

## :material-map-marker-path: See also

- [Fitness Functions Explained](fitness_functions.md) — how `new` coverage
  values feed into seed-pool selection.
- [Model Coverages](../streamlit-and-visualizations/model_coverages.md) —
  viewing recorded coverage after a run.
- [Storage Architecture](../architecture/storage.md#dataset-fingerprints-and-caches) —
  how coverage bound calculations are cached.
