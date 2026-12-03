---
icon: material/chart-line
---

# Model Coverages

The **Model Coverages** page displays activation-based coverage values recorded
during fuzzing or Best-of-N testing campaigns.

The page reads:

```text
coverage/coverage.csv
```

!!! tip "Not sure what these metrics mean?"
    See [Coverage Metrics Explained](../concepts/coverage_metrics.md) for a
    plain-language explanation of `neuron_activation`, `k_multisection`, and
    `jensen_shannon` before interpreting the charts below.

## :material-play-circle-outline: Opening coverage results

1. Load a completed run in **Overview**.
2. Open **Model Coverages**.
3. Review every coverage metric recorded in the selected run.

The page automatically renders charts based on the coverage names in the
artifact.

!!! info
    Coverage data is produced only when the campaign configures coverage
    strategies and the model returns usable activations.

## :material-chart-line: Total coverage

Coverage entries whose names contain `total` are shown as line charts.

Total coverage represents the cumulative coverage reached across all evaluated
inputs so far.

A rising total-coverage curve indicates that the campaign continues to explore
new model behaviour according to the configured metric.

## :material-chart-bar: New coverage

Coverage entries whose names contain `new` are shown as grouped bar charts.

Each bar represents the coverage newly reached by one selected seed batch during
an iteration.

New coverage is especially useful for coverage-driven fitness functions.

```yaml
fitness_function:
  style: coverage_efficiency

coverage_model:

  - style: k_multisection

    coverage_type: new
    alias: ffCoverage
    k: 20
```

## :material-chart-bar-stacked: Batch coverage

Coverage entries whose names contain `batch` are shown as stacked bar charts.

Batch coverage represents coverage achieved by the current iteration's inputs.
Unlike total coverage, it does not necessarily accumulate over the entire run.

## :material-alert-outline: Missing coverage data

If the page reports that coverage data is unavailable, check that:

1. the intended run was loaded in **Overview**;
2. the campaign created `coverage/coverage.csv`;
3. the model returned activations; and
4. coverage initialization completed successfully.

!!! warning
    Activation-based coverage metrics cannot work when the model does not
    return usable activations. See
    [Troubleshooting & FAQ](../reference/troubleshooting.md#coverage)
    for more.