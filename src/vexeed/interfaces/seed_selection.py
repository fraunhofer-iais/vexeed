"""Interface and base spec for seed selection strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from vexeed.utils.strict_model import StrictSpec


class SeedSelectionSpec(StrictSpec):
    """Base fields shared by all seed selection spec variants.

    Used as the Annotated base type so Pylance can resolve
    common attributes accessed in campaign code.
    """

    style: str
    nr_batches_per_it: int | None = None


class SeedSelectionStrategy(ABC):
    """Base class for seed selection strategies."""

    def __init__(self) -> None:
        """Initialises the SeedSelectionStrategy."""
        self._nr_batches_to_choose_per_it: int | None = None
        super().__init__()

    @abstractmethod
    def choose_batches_from_pool(self, seedpool) -> tuple[np.ndarray, np.ndarray]:
        """Chooses batches from the seed pool for mutation.

        Args:
            seedpool (SeedPool): The seed pool to choose from.

        Returns:
            tuple[np.ndarray, np.ndarray]: The chosen batches and their pool indices.
        """
        pass

    @property
    def nr_batches_to_choose_per_it(self) -> int | None:
        """The number of batches to choose per iteration."""
        return self._nr_batches_to_choose_per_it

    @nr_batches_to_choose_per_it.setter
    def nr_batches_to_choose_per_it(self, value: int) -> None:
        self._nr_batches_to_choose_per_it = value
