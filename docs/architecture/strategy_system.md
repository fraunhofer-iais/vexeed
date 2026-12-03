---
icon: material/puzzle-outline
---

# Strategy System and Extensions

The tool uses a registry-based strategy system to keep campaign logic
independent from concrete implementations.

A campaign configuration selects behaviour through a small discriminator field,
such as a mutation `type`, a coverage `style`, or a seed-initialization
`method`. The registry resolves that configuration to the corresponding Python
class.

This design makes built-in behaviour replaceable and allows project-specific
strategies to be added without modifying the core campaign classes.

!!! tip "Want a hands-on walkthrough instead?"
    See [Write a Custom Strategy](../tutorials/custom_strategy.md) for a
    step-by-step tutorial that builds, registers, and runs a new mutation
    strategy from an empty `custom_strategies/` folder.

## :material-puzzle-outline: Strategy categories

The tool uses registries for several extension points. A campaign does not
instantiate these classes directly. Instead, it validates the configured
strategy specification and asks the relevant registry to create the selected
implementation.

| Extension type | Registry | Configuration discriminator | Used for |
|---|---|---|---|
| Coverage metric | `coverage` | `style` | Measuring behaviour from model activations. |
| Fitness function | `fitness` | `style` | Ranking seed-pool batches for later selection. |
| Termination criterion | `termination` | `style` | Deciding when a fuzzing campaign stops. |
| Seed selection strategy | `seed_selection` | `style` | Choosing batches from an existing seed pool. |
| Initial seed-selection strategy | `initial_seed_selection` | `type` | Selecting inputs that form the initial seed pool. |
| Seed-population builder | `seed_population_builder` | `modality` | Loading data and constructing initial seeds for an input modality. |
| Mutation | `mutation` | `type` | Creating changed child inputs from existing seeds. |
| Oracle | `oracle` | `style` | Identifying defects or other interesting model behaviour. |
| Embedding backend | `embedding` | `backend` | Creating embeddings for seed-initialization strategies. |
| Dimensionality-reduction strategy | `dimensionality_reduction` | `type` | Reducing embeddings before cluster-based seed selection. |

!!! note
    The `mutation_strategy` campaign block itself is not resolved through a
    registry. It configures the built-in, probability-based mutation engine,
    which samples and executes one of the registered `mutation` strategies
    above for every seed each iteration. Only the individual entries listed
    under `mutation_strategy.mutations` (selected by their `type` field) go
    through the `mutation` registry.

For a description of every *built-in* mutation, coverage metric, and fitness
function (not just how to select one, but what it actually does), see the
[Mutation Catalog](../concepts/mutation_catalog.md),
[Coverage Metrics Explained](../concepts/coverage_metrics.md), and
[Fitness Functions Explained](../concepts/fitness_functions.md).

For example, this configuration selects the built-in metamorphic oracle:

```yaml
oracle:
  style: metamorphic
```

See [Model Fuzzing](../campaigns/model_fuzzing.md) for how this oracle is used
inside a campaign.

This configuration selects the rule-based mutation implementation:

```yaml
mutations:

  - type: rule

    style: swap_char
    weight: 1
```

See [Model Fuzzing](../campaigns/model_fuzzing.md) or
[Best-of-N Testing](../campaigns/best_of_n.md) for mutation strategy examples
in context.

## :material-file-code-outline: A strategy has a specification and implementation

A strategy normally contains two related classes:

- a nested Pydantic `Spec` model that validates YAML configuration; and
- the strategy implementation that receives the validated specification.

The nested specification declares the discriminator as a `Literal`. This lets
Pydantic select the correct strategy specification before the campaign starts.

A minimal custom oracle looks like this:

```python
    from typing import Literal

    import numpy as np
    from pydantic import Field

    from vexeed.interfaces.oracle import Oracle
    from vexeed.registry import oracle
    from vexeed.utils.strict_model import StrictSpec


    @oracle.register("always_flag")
    class AlwaysFlagOracle(Oracle):
        class Spec(StrictSpec):
            style: Literal["always_flag"] = Field(default="always_flag")

        def __init__(self, spec: Spec | None = None) -> None:
            pass

        def check_oracle(self, batch: np.ndarray) -> np.ndarray:
            return np.ones_like(batch, dtype=float)
```

The strategy can then be selected in a fuzzing configuration:

```yaml
oracle:
  style: always_flag
```

!!! warning
    A custom oracle like `always_flag` is useful only for development or
    demonstrations. A real oracle should return scores that have a meaningful
    interpretation for the tested model.

## :material-folder-plus-outline: Adding custom strategies

Project-specific strategies belong in the repository-level
`custom_strategies` directory.

Create the directory as a Python package:

    custom_strategies/
        __init__.py
        my_oracle.py

The tool discovers this directory during startup, after importing the
built-in strategies.

A strategy can also be placed in a subpackage:

    custom_strategies/
        __init__.py
        text_testing/
            __init__.py
            custom_mutations.py

Using `__init__.py` files is recommended for both the top-level folder and
subfolders. It makes discovery predictable and allows normal Python imports
within the custom strategy package.

## :material-magnify-scan: How discovery works

Application startup calls strategy discovery before campaign specifications are
built.

Discovery imports the built-in `strategies` package recursively. It then imports
modules in `custom_strategies`. Registration decorators execute while those
modules are imported.

This means a custom strategy is available only if:

- its Python module can be imported successfully;
- it imports the shared root-level `registry` module;
- it is decorated with the correct registry registration call; and
- it defines a valid nested `Spec` class when configuration validation is
  required.

!!! warning
    Import the registry using paths consistent with the application code.

    Use:

        from vexeed.registry import oracle

    Do not create a second registry module through an alternative import path,
    such as `src.registry`. Registering a strategy in a different module instance
    makes it invisible to campaign configuration.

## :material-dna: Example custom mutation

Mutations require a little more structure because they operate on resources.

The example below creates a simple mutation that appends a marker to a text
resource. It is intentionally simple and is meant to illustrate the extension
shape rather than serve as a semantic-preserving production mutation.

```python
    from typing import Literal

    from pydantic import Field

    from vexeed.interfaces.mutation import TextMutation
    from vexeed.registry import mutation
    from vexeed.strategies.resources.columnar import ColumnarResource
    from vexeed.utils.strict_model import StrictSpec


    @mutation.register("append_marker")
    class AppendMarkerMutation(TextMutation):
        class Spec(StrictSpec):
            type: Literal["append_marker"] = Field(default="append_marker")
            style: str = Field(default="append_marker")
            weight: float = Field(default=1.0, gt=0)

        def __init__(self, spec: Spec, **kwargs) -> None:
            self.marker = " [mutated]"
            super().__init__(spec)

        def mutate(
            self,
            inp: ColumnarResource,
            random_seed: int,
            org_label: str | None = None,
        ) -> ColumnarResource:
            return ColumnarResource(
                value=inp.value + self.marker,
                original_resource=False,
            )

        def __str__(self) -> str:
            return "AppendMarkerMutation"
```

Use it in YAML:

```yaml
mutation_strategy:
  style: probability_based
  mutations:

    - type: append_marker

      style: append_marker
      weight: 1
```

## :material-chart-scatter-plot: Extending coverage

Coverage implementations inherit from `NNCoverage`.

A coverage strategy receives model activations through `update_activations()`
and reports values through `get_coverage()`. Its specification declares which
coverage views it supports, such as `new`, `total`, or `batch`.

Coverage registry instances are cached. Configurations that differ only in
their requested coverage type or alias can reuse the same underlying coverage
instance.

This allows one metric to expose several views without maintaining duplicate
activation state. Recorded coverage views can later be inspected on the
[Model Coverages](../streamlit-and-visualizations/model_coverages.md) dashboard
page.

!!! tip
    For a custom fitness function that relies on coverage, ask the
    [iteration state](iteration_state.md) for a named alias. Give the relevant
    coverage configuration the same alias in YAML.

## :material-check-decagram-outline: Choosing the right extension point

Add a mutation when you want to generate new input variants.

Add an oracle when you want to define a different condition for identifying
interesting or defective behaviour.

Add a [coverage metric](fuzzing_loop.md) when you want to measure a new aspect
of model activations.

Add a fitness function when you want to change how seed-pool batches are
ranked.

Add a termination criterion when you want to stop campaigns based on a new
condition.

Add a seed-selection or initialization strategy when you want to change how
inputs enter or are selected from the pool.

## :material-test-tube: Validating custom strategies

Before using a custom strategy in a long campaign, verify that discovery and
configuration validation work.

A useful development check is to start the application with the intended
configuration and confirm that no registry or Pydantic validation error occurs.
For mutation, coverage, or oracle strategies, begin with a small campaign and a
low iteration limit.

!!! note
    Strategy modules are imported during application startup. Restart the
    application after changing a custom strategy so that Python imports the
    updated module.

!!! tip "Editor autocomplete for your new strategy"
    A custom strategy is fully usable in YAML as soon as discovery picks it
    up — an editor just won't know about it yet. Run
    [`vexeed schema`](../reference/cli.md#schema) to regenerate the JSON
    Schema used for editor-side YAML validation and autocomplete, so your new
    strategy's fields show up the same way built-in ones do. This requires a
    YAML extension capable of consuming JSON Schema mappings; see
    [Editor validation and autocomplete](../get-started/configuration.md#editor-validation-and-autocomplete)
    for setup.

!!! tip "Still not showing up?"
    See [Troubleshooting & FAQ](../reference/troubleshooting.md#custom-strategies)
    for a step-by-step checklist.