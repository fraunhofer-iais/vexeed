"""Interface for oracles that judge how interesting seeds are."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Oracle(ABC):
    """Base class for Oracles.

    An Oracle evaluates and decides how interesting the seeds in a batch of given
    seeds are.
    """

    @abstractmethod
    def check_oracle(self, batch: np.ndarray) -> np.ndarray:
        """Compares the label with the prediction and returns an oracle value.

        Args:
            batch (np.ndarray): The batch of seeds to be evaluated.
                Shape: (numberBatches, poolBatchSize), dtype: object.

        Returns:
            np.ndarray: Values between 0 and 1 indicating how interesting each
                corresponding seed is.
                Shape: (numberBatches, poolBatchSize), dtype: float.
        """
