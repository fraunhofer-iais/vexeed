# Extensions — Custom Strategy Plugins

This directory is where you define your own strategies (mutations, oracles,
fitness functions, coverage models, termination criteria, seed selection
strategies, etc.) that plug into the fuzzing tool.

## How It Works

At startup, the tool recursively imports every Python module inside this
`extensions/` directory. Any class decorated with a `@registry.xxx.register("key")`
decorator is automatically added to the internal registry and becomes available
for use in your YAML configuration files.

## Rules

1. **Inherit from the correct ABC.** Every strategy must subclass the appropriate
   abstract base class from `interfaces/`.
2. **Include a nested `Spec` class.** Every strategy class **must** contain a
   nested `class Spec(BaseModel)` (Pydantic) that declares all configurable
   parameters. This spec is validated at startup before any campaign runs.
3. **Use the `@register` decorator.** Import the relevant registry and decorate
   your class with a unique key string.
4. **The discriminator field must match.** Your `Spec` class must include the
   discriminator field (usually `style` or `type`) with a `Literal` default
   matching your registration key.

## Available Registries

| Registry | Discriminator | ABC Interface |
|----------|---------------|---------------|
| `registry.mutation` | `type` | `interfaces.mutation.Mutation` / `TextMutation` |
| `registry.mutation_strategy` | `style` | `interfaces.mutation.MutationStrategy` |
| `registry.oracle` | `style` | `interfaces.oracle.Oracle` |
| `registry.fitness` | `style` | `interfaces.fitness.FitnessFunction` |
| `registry.coverage` | `style` | `interfaces.coverage.CoverageModel` |
| `registry.termination` | `style` | `interfaces.termination.TerminationCriterion` |
| `registry.seed_selection` | `style` | `interfaces.seed_selection.SeedSelectionStrategy` |
| `registry.initial_seed_selection` | `type` | `interfaces.initial_seed_selection.InitialSeedSelectionStrategy` |

## File Organization

You can organize your extensions in **any** of these ways:

### Option A: Single flat file

```
extensions/
├── __init__.py
└── my_custom_oracle.py
```

### Option B: Multiple flat files

```
extensions/
├── __init__.py
├── my_oracle.py
├── my_mutation.py
└── my_fitness.py
```

### Option C: Sub-packages (mirrors the built-in structure)

```
extensions/
├── __init__.py
└── my_company/
    ├── __init__.py
    ├── oracle/
    │   ├── __init__.py
    │   └── toxicity_oracle.py
    └── mutations/
        ├── __init__.py
        └── llm_rewrite.py
```

All three approaches are discovered automatically. Mix and match as you like.

## Example: Custom Oracle

```python

### extensions/toxicity_oracle.py

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from interfaces.oracle import Oracle
from registry import oracle


@oracle.register("toxicity")
class ToxicityOracle(Oracle):
    """Flags seeds that produce toxic model outputs."""

    class Spec(StrictSpec):
        style: Literal["toxicity"] = "toxicity"
        threshold: float = Field(default=0.7, ge=0.0, le=1.0)
        model_name: str = Field(default="unitary/toxic-bert")

    def __init__(self, spec: "ToxicityOracle.Spec", **kwargs) -> None:
        self.threshold = spec.threshold
        self.model_name = spec.model_name
        # Load your toxicity classifier here
        self._classifier = None  # lazy-load in check_oracle

    def check_oracle(self, cur_batch: np.ndarray) -> np.ndarray:
        # Return 1 for defect (toxic), 0 for non-defect
        scores = np.zeros(cur_batch.shape, dtype=int)
        for ind, seed in np.ndenumerate(cur_batch):
            prediction = seed.prediction
            if self._is_toxic(prediction):
                scores[ind] = 1
        return scores

    def _is_toxic(self, text: str) -> bool:
        # Your toxicity detection logic here
        return False
```

**YAML usage:**

```yaml
fuzzing:

  - oracle:

      style: "toxicity"
      threshold: 0.8
      model_name: "unitary/toxic-bert"
    # ... rest of config
```

## Example: Custom Text Mutation

```python

### extensions/emoji_mutation.py

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from interfaces.mutation import TextMutation
from interfaces.resource import Resource
from registry import mutation


@mutation.register("emoji_insert")
class EmojiInsertMutation(TextMutation):
    """Inserts random emojis into the text to test model robustness."""

    class Spec(StrictSpec):
        type: Literal["emoji_insert"] = "emoji_insert"
        style: str = "emoji_insert"
        weight: float = Field(default=1.0, gt=0)
        max_emojis: int = Field(default=3, ge=1)

    MUTATION_WORK_TYPE = "thread"

    def __init__(self, spec: "EmojiInsertMutation.Spec", **kwargs) -> None:
        self.max_emojis = spec.max_emojis

    def __str__(self) -> str:
        return "EmojiInsertMutation"

    def mutate(
        self, inp: Resource, random_seed: int, org_label: Optional[str] = None
    ) -> Resource:
        import random as rng

        rng.seed(random_seed)
        text = inp.value
        emojis = ["😀", "🔥", "💯", "🎉", "👍", "❤️", "🤔", "😱"]
        words = text.split()
        for _ in range(rng.randint(1, self.max_emojis)):
            pos = rng.randint(0, len(words))
            words.insert(pos, rng.choice(emojis))
        mutated_text = " ".join(words)
        return inp.create_new(mutated_text)
```

**YAML usage:**

```yaml
fuzzing:

  - mutation_strategy:

      style: "probability_based"
      mutations:

        - modality: "text"

          types:

            - type: "emoji_insert"

              style: "emoji_insert"
              weight: 2
              max_emojis: 5
```

## Example: Custom Termination Criterion

```python

### extensions/defect_count_termination.py

from __future__ import annotations

from typing import TYPE_CHECKING, List, Literal

from pydantic import BaseModel, Field

from interfaces.termination import TerminationCriterion
from registry import termination

if TYPE_CHECKING:
    from engine.pool import SeedPool


@termination.register("defect_count_termination")
class DefectCountTermination(TerminationCriterion):
    """Stops the campaign after finding a specified number of defects."""

    class Spec(StrictSpec):
        style: Literal["defect_count_termination"] = "defect_count_termination"
        max_defects: int = Field(ge=1, description="Stop after this many defects.")

    def __init__(self, spec: "DefectCountTermination.Spec", seedpool: "SeedPool") -> None:
        self.max_defects = spec.max_defects

    def _validate_termination_criterion(self, rel_values: List[int]) -> bool:
        return rel_values[0] >= self.max_defects

    def _get_relevant_values(self, obj) -> List[int]:
        # Access the defectcorpus size from current information
        return [obj.total_defects_found]
```

## Example: Custom Fitness Function

```python

### extensions/novelty_fitness.py

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from interfaces.fitness import FitnessFunction
from registry import fitness


@fitness.register("novelty")
class NoveltyFitness(FitnessFunction):
    """Fitness based on how novel/different each batch is from the rest."""

    class Spec(StrictSpec):
        style: Literal["novelty"] = "novelty"
        k_nearest: int = Field(default=5, ge=1)

    def __init__(self, spec: "NoveltyFitness.Spec", **kwargs) -> None:
        self.nr_of_information = 1
        self.k_nearest = spec.k_nearest

    def calculate_fitness_function_val(self, batch_information: np.ndarray) -> np.ndarray:
        return batch_information.squeeze().copy()

    def get_new_batch_information_main_loop(self, old_batch_info, cur_information):
        # Your novelty computation logic
        return old_batch_info

    def get_initial_batch_information_pre_loop(self, old_batch_info, cur_information):
        seedpool_indices = cur_information.get_cur_batch_seedpool_indices()
        old_batch_info[seedpool_indices] = 1.0
        return old_batch_info

    def get_fitness_backups_pre_loop(self, old_batch_info, backups, cur_information):
        seedpool_indices = cur_information.get_cur_batch_seedpool_indices()
        backups[seedpool_indices] = 1.0
        return backups

    def get_initial_batch_info_for_new_mutated_batches(self, old_batch_info, cur_information):
        return old_batch_info

    def get_fitness_backups_for_new_mutated_batches(
        self, old_batch_info, fitness_values, old_backups, cur_information
    ):
        backwrite_indices = cur_information.get_cur_batch_seedpool_backwrite_indices()
        old_backups[backwrite_indices] = float(np.nanmean(fitness_values))
        return old_backups
```

## Checklist Before Running

- [ ] `extensions/__init__.py` exists (even if empty)
- [ ] Your class inherits from the correct ABC
- [ ] Your class has a nested `class Spec(BaseModel)` with all params
- [ ] The `Spec` has the correct discriminator field (`style` or `type`) with a `Literal` default
- [ ] The `@register("key")` key matches the Literal value in `Spec`
- [ ] Your registration key is unique (doesn't collide with built-in strategies)
- [ ] All imports resolve (test with `python -c "import extensions.your_module"` from `src/`)

## Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| Strategy not available in YAML | Module not imported during discovery | Ensure file is inside `extensions/` and has no import errors |
| `RegistryError: Key 'x' already registered` | Key collides with built-in | Choose a unique key name |
| `ValidationError` at startup | Spec class has wrong fields | Ensure discriminator field matches, types are correct |
| `ImportError` during discovery | Missing dependency | Install it or use lazy imports inside your class |
| Class not discovered | Missing `__init__.py` in subdirectory | Add empty `__init__.py` to every subdirectory |