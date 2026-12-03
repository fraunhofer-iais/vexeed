"""Metamorphic oracle."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vexeed.interfaces.oracle import Oracle
from vexeed.registry import oracle
from vexeed.utils.strict_model import StrictSpec


@oracle.register("metamorphic")
class MetamorphicOracle(Oracle):
    """A simple oracle that checks whether the prediction differs from the label."""

    class Spec(StrictSpec):
        """Specification for the metamorphic oracle."""

        style: Literal["metamorphic"] = Field(
            description="Discriminator that selects the metamorphic oracle."
        )

    def __init__(self, spec: Spec | None = None) -> None:
        """Initialises the MetamorphicOracle.

        Args:
            spec (Spec | None): Optional specification. Accepted for uniform
                registry-based creation but contains no configurable parameters.
        """

    def check_oracle(self, batch: np.ndarray) -> np.ndarray:
        """Compares the label with the prediction.

        Returns 0 if they match and 1 if they differ.

        Args:
            batch (np.ndarray): The batch of seeds to be evaluated.
                Shape: (numberBatches, poolBatchSize), dtype: object.

        Returns:
            np.ndarray: 0 if the seed's label matches its prediction, 1 if they
                differ, for each seed in the batch.
                Shape: (numberBatches, poolBatchSize), dtype: float.
        """
        scores = np.zeros_like(batch)
        for ind, seed in np.ndenumerate(batch):
            scores[ind] = 1 if seed.label != seed.cur_prediction else 0
        return scores
