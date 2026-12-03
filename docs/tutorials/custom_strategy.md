---
icon: material/puzzle-plus-outline
---

# Tutorial: Write a Custom Strategy

This tutorial walks through adding a brand-new **mutation** strategy from an
empty `custom_strategies/` folder to a running (tiny) fuzzing campaign. The
same steps apply to any other extension point — oracle, coverage, fitness
function, termination criterion, or seed selection — just with a different
base class and registry. See
[Strategy System and Extensions](../architecture/strategy_system.md) for the
full list of extension points before you start.

!!! tip "Not limited to text"
    The mutation built below happens to operate on text because the bundled
    IMDB example does. The same registry mechanism works for any data
    shape — a numeric feature, a categorical column, an image, or a dict of
    several columns — by implementing `mutate()` against the appropriate
    `Resource` type instead of treating `ColumnarResource.value` as a plain
    string. See
    [Mutation Catalog — Beyond text](../concepts/mutation_catalog.md#beyond-text-mutations-for-other-modalities)
    for the shape of that change.

## :material-numeric-1-circle-outline: Create the folder structure

From the project root:

```bash
mkdir -p custom_strategies
touch custom_strategies/__init__.py
touch custom_strategies/my_mutations.py
```

!!! info
    `custom_strategies/__init__.py` must exist so the folder is discovered as
    a proper Python package. Subfolders should also have their own
    `__init__.py` if you organize strategies into groups.

## :material-numeric-2-circle-outline: Implement the strategy

Write a mutation that duplicates every word in the input (a deliberately
simple, obviously-visible transformation, useful for confirming the pipeline
works end-to-end before writing something more subtle):

```python
### custom_strategies/my_mutations.py

from typing import Literal

from pydantic import Field

from vexeed.interfaces.mutation import TextMutation
from vexeed.registry import mutation
from vexeed.strategies.resources.columnar import ColumnarResource
from vexeed.utils.strict_model import StrictSpec


@mutation.register("double_words")
class DoubleWordsMutation(TextMutation):
    """Duplicates every word in the input, separated by a space."""

    class Spec(StrictSpec):
        type: Literal["double_words"] = Field(default="double_words")
        style: str = Field(default="double_words")
        weight: float = Field(default=1.0, gt=0)

    def __init__(self, spec: Spec, **kwargs) -> None:
        pass

    def mutate(
        self,
        inp: ColumnarResource,
        random_seed: int,
        org_label: str | None = None,
    ) -> ColumnarResource:
        doubled = " ".join(word + " " + word for word in inp.value.split())
        return ColumnarResource(value=doubled, original_resource=False)

    def __str__(self) -> str:
        return "DoubleWordsMutation"
```

!!! warning
    Always import the registry as `from vexeed.registry import mutation`
    (or the equivalent for other categories: `oracle`, `coverage`, `fitness`,
    `termination`, `seed_selection`, ...). Importing a *different* module
    path that happens to define an equivalent-looking `registry` object will
    register your strategy somewhere the campaign loader never looks.

## :material-numeric-3-circle-outline: Confirm it's discovered

Restart anything that might have the old code cached (strategy modules are
imported once at startup), then list every mutation the tool currently
knows about:

```bash
vexeed strategies mutation
```

```text
mutation  (discriminator: 'type')

  - LLM
  - double_words
  - rule
```

If `double_words` is missing, see
[Validating custom strategies](../architecture/strategy_system.md#validating-custom-strategies)
and [Troubleshooting](../reference/troubleshooting.md).

## :material-numeric-4-circle-outline: Use it in a config

Add it to a `fuzzing` (or `bestOfN`) block's `mutation_strategy.mutations`:

```yaml
fuzzing:

  - termination_criterion:

      - style: "iteration_count_termination"

        max_iterations: 5
    model:
      name: "IMDB/Distilbert"
      prediction_parameters:
        batch_size: 64
    seed_selection_strategy:
      style: "fitness_based"
      nr_batches_per_it: 2
    fitness_function:
      style: "constant"
    oracle:
      style: "metamorphic"
    mutation_strategy:
      style: "probability_based"
      mutations:

        - type: "double_words"

          style: "double_words"
          weight: 1
    coverage_model: []
    seed_pool:
      initial_pool_size: 4
      pool_batch_size: 2
      max_pool_size: 8
      nr_considered_for_removal: 2
      seed_initialization:
        modality: columnar
        method:
          type: "random"
      data_spec:
        input_data:
          type: sql
          value: |
            SELECT "review" FROM "IMDB"."development_set"
        label_data:
          type: sql
          value: |
            SELECT "sentiment" FROM "IMDB"."development_set"
```

## :material-numeric-5-circle-outline: Run a small campaign

```bash
vexeed validate configs/my_custom_strategy.yml
vexeed fuzzing  configs/my_custom_strategy.yml -n custom_strategy_smoke_test
```

With `max_iterations: 5` and a tiny pool, this finishes quickly. Open the run
in MLflow or the
[Seed Visualizer](../streamlit-and-visualizations/seed_visualizer.md) and
confirm you see mutation labels like `DoubleWordsMutation` in the mutation
history.

## :material-arrow-up-bold: Adapting this to other extension points

| Extension point | Base class | Registry | Discriminator field |
|---|---|---|---|
| Mutation | `vexeed.interfaces.mutation.TextMutation` (or `Mutation`) | `mutation` | `type` |
| Oracle | `vexeed.interfaces.oracle.Oracle` | `oracle` | `style` |
| Coverage metric | `vexeed.interfaces.coverage.NNCoverage` | `coverage` | `style` |
| Fitness function | `vexeed.interfaces.fitness.FitnessFunction` | `fitness` | `style` |
| Termination criterion | `vexeed.interfaces.termination.TerminationCriterion` | `termination` | `style` |
| Seed selection | `vexeed.interfaces.seed_selection.SeedSelectionStrategy` | `seed_selection` | `style` |

Each follows the same pattern: a nested `Spec` (Pydantic model) declaring the
discriminator as a `Literal`, a constructor accepting that spec, and a
`@registry.<category>.register("your_key")` decorator. See
[A strategy has a specification and implementation](../architecture/strategy_system.md#a-strategy-has-a-specification-and-implementation)
for the general shape, and the built-in strategies under
`src/vexeed/strategies/` for real examples to copy from.

## :material-map-marker-path: Next steps

- [Strategy System and Extensions](../architecture/strategy_system.md) — the
  full registry mechanism and discovery rules.
- [Mutation Catalog](../concepts/mutation_catalog.md) — every built-in
  mutation, for comparison, plus notes on adapting mutations to other data
  modalities.
- [Fitness Functions Explained](../concepts/fitness_functions.md) and
  [Coverage Metrics Explained](../concepts/coverage_metrics.md) — if you're
  extending those categories instead.