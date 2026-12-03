"""Fitness-based seed selection strategy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field

from vexeed.interfaces.seed_selection import SeedSelectionStrategy
from vexeed.registry import seed_selection
from vexeed.utils.strict_model import StrictSpec

if TYPE_CHECKING:
    from vexeed.core.pool import SeedPool


@seed_selection.register("fitness_based")
class FitnessBasedSeedSelectionStrategy(SeedSelectionStrategy):
    """Selects seeds from the pool based on a fitness-function probability distribution."""

    class Spec(StrictSpec):
        """Seed-selection strategy that samples batches based on fitness-derived probabilities."""

        style: Literal["fitness_based"] = Field(
            description="Discriminator that selects the 'fitness_based' seed selection strategy."
        )
        nr_batches_per_it: int = Field(
            description="Number of batches to select from the pool per iteration."
        )

    def __init__(self, spec: Spec) -> None:
        """Initialises the FitnessBasedSeedSelectionStrategy.

        Args:
            spec (Spec): The specification containing ``nr_batches_per_it``, which
                controls how many batches are chosen from the pool on each fuzzing
                iteration.
        """
        super().__init__()
        self._nr_batches_to_choose_per_it = spec.nr_batches_per_it

    def choose_batches_from_pool(self, seedpool: SeedPool) -> tuple[np.ndarray, np.ndarray]:
        """Chooses batches from the given seed pool based on the fitness values.

        The number of batches chosen is specified by ``nr_batches_to_choose_per_it``
        and must be set before calling this method.

        Args:
            seedpool (SeedPool): The seed pool with updated fitness values to choose from.

        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing a 2D array of chosen
                batches (shape: (n, poolBatchSize), dtype: object) and a 1D array of
                the corresponding chosen indices (shape: (n,), dtype: int).

        Raises:
            AssertionError: If ``nr_batches_to_choose_per_it`` has not been set.
        """
        assert self._nr_batches_to_choose_per_it is not None, (
            "Number of batches to choose per iteration needs to be set."
        )
        # Choose n index seeds according to the probability distribution
        # given by the fitness values
        index_vals = np.random.choice(
            seedpool.pool.shape[0],
            size=self._nr_batches_to_choose_per_it,
            replace=False,
            p=seedpool.fitness_probabilities,
        )
        # Now return the corresponding rows.
        # Make a copy of the array just to be sure that nothing is changed
        # (access only creates a view).
        return seedpool.pool[index_vals].copy(), index_vals
