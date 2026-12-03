"""Best-of-N seed selection strategy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field

from vexeed.interfaces.seed_selection import SeedSelectionStrategy
from vexeed.registry import seed_selection
from vexeed.utils.strict_model import StrictSpec

if TYPE_CHECKING:
    from vexeed.core.pool import SeedPool


@seed_selection.register("best_of_n")
class BestOfNSeedSelectionStrategy(SeedSelectionStrategy):
    """Selects the batches from the seed pool that have a fitness value of 0."""

    class Spec(StrictSpec):
        """Seed-selection strategy spec identified by the discriminator field ``style``.

        This variant selects batches based on value-based criteria
        (implementation-dependent).
        """

        style: Literal["best_of_n"] = Field(
            description="Discriminator that selects the 'best_of_n' seed selection strategy."
        )

    def __init__(self, spec: Spec | None = None) -> None:
        """Initialises the ValueBasedSeedSelectionStrategy.

        Args:
            spec (Spec | None): Optional specification. Accepted for uniform
                registry-based creation but contains no configurable parameters
                beyond the discriminator.
        """
        super().__init__()

    def choose_batches_from_pool(self, seedpool: SeedPool) -> tuple[np.ndarray, np.ndarray]:
        """Chooses all batches from the pool that have a fitness value of 0.

        Args:
            seedpool (SeedPool): The seed pool.

        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing the chosen batches
                (shape: (n, poolBatchSize), dtype: object) and the corresponding
                indices (shape: (n,), dtype: int).
        """
        # Select all slots whose fitness value is exactly 0 (not yet mutated / defect-free)
        index_vals = np.where(seedpool.fitness_vals == 0)[0]
        return seedpool.pool[index_vals], index_vals

    @property
    def nr_batches_to_choose_per_it(self) -> int | None:
        """Always returns None for this strategy.

        The value-based strategy selects all eligible slots unconditionally,
        so the concept of a fixed per-iteration count does not apply.
        """
        return None

    @nr_batches_to_choose_per_it.setter
    def nr_batches_to_choose_per_it(self, value: int) -> None:
        """Setting this attribute has no effect for this strategy.

        Args:
            value (int): The value to set (ignored).
        """
        self._nr_batches_to_choose_per_it = None
