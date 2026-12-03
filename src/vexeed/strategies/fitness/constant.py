"""Constant fitness function."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from vexeed.interfaces.fitness import FitnessFunction
from vexeed.registry import fitness
from vexeed.utils.strict_model import StrictSpec


@fitness.register("constant")
class FitnessFunctionConstant(FitnessFunction):
    """Assigns a constant fitness value of 1 to every batch."""

    class Spec(StrictSpec):
        """Specification for the constant fitness function."""

        style: Literal["constant"] = Field(
            description="Discriminator that selects the constant fitness function."
        )

    def __init__(self, spec: Spec | None = None) -> None:
        """Initialises the FitnessFunctionConstant.

        Args:
            spec (Spec | None): Optional specification. Accepted for uniform
                registry-based creation but contains no configurable parameters.
        """
        self.nr_of_information: int = 1

    def calculate_fitness_function_val(
        self,
        batch_information: np.ndarray,
    ) -> np.ndarray:
        """Returns the constant fitness value.

        Args:
            batch_information (np.ndarray): The information about each batch.
                Shape: (poolsize, numberInformation), dtype: float.

        Returns:
            np.ndarray: The calculated fitness values for the batches.
                Shape: (numberBatches,), dtype: float.
        """
        return batch_information.squeeze()

    def get_new_batch_information_main_loop(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Returns the constant batch information (all ones) unchanged.

        Args:
            old_batch_info (np.ndarray): The old batch information containing a row
                of 1 for each batch. Shape: (poolsize, numberInformation), dtype: float.
            iteration_state (FuzzingIterationState): The current information for the
                mutated batch and the loop state.

        Returns:
            np.ndarray: An array of 1.
                Shape: (poolsize, numberInformation), dtype: float.
        """
        return old_batch_info

    def get_initial_batch_information_pre_loop(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Initialises the batch information for the current selected batch with 1.

        Args:
            old_batch_info (np.ndarray): The batch information, initially containing
                only ``np.nan`` values.
                Shape: (numberBatches, numberInformation), dtype: float.
            iteration_state (FuzzingIterationState): The current information for the
                current batch and iteration.

        Returns:
            np.ndarray: An array of 1.
                Shape: (nr_batches, numberInformation), dtype: float.
        """
        seedpool_indices = iteration_state.get_batch_pool_indices()
        old_batch_info[seedpool_indices] = np.ones(
            (seedpool_indices.shape[0], self.nr_of_information), dtype=float
        )
        return old_batch_info

    def get_fitness_backups_pre_loop(
        self,
        old_batch_info: np.ndarray,
        backups: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Initialises the fitness backup values with a constant value of 1.

        Args:
            old_batch_info (np.ndarray): The old batch information containing relevant
                details for each batch. Shape: (poolsize, numberInformation), dtype: float.
            backups (np.ndarray): The current or old backup fitness values for the
                batches. Shape: (poolsize,), dtype: float.
            iteration_state (FuzzingIterationState): The current information for the
                current batch and iteration.

        Returns:
            np.ndarray: The initialised fitness values of 1 for each batch.
                Shape: (poolsize,), dtype: float.
        """
        seedpool_indices = iteration_state.get_batch_pool_indices()
        backups[seedpool_indices] = np.ones(seedpool_indices.shape[0], dtype=float)
        return backups

    def get_initial_batch_info_for_new_mutated_batches(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Sets the new batch information after a batch is added back to the pool as 1.

        Args:
            old_batch_info (np.ndarray): The old batch information containing relevant
                details for each batch. Shape: (poolsize, numberInformation), dtype: float.
            iteration_state (FuzzingIterationState): The current information for the current
                batch and iteration, including insertion indices.

        Returns:
            np.ndarray: An array of 1.
                Shape: (poolsize, numberInformation), dtype: float.
        """
        return old_batch_info

    def get_fitness_backups_for_new_mutated_batches(
        self,
        old_batch_info: np.ndarray,
        fitness_values: np.ndarray,
        old_backups: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Initialises the fitness values for new mutated batches.

        The initial fitness values for a new mutated batch are not computed from the
        batch information because there is no information available yet. The initial
        values will be set as the mean of the other fitness values.

        Args:
            old_batch_info (np.ndarray): The old batch information containing relevant
                details for each batch. Shape: (poolsize, numberInformation), dtype: float.
            fitness_values (np.ndarray): The current fitness values for the batches.
                Shape: (poolsize,), dtype: float.
            old_backups (np.ndarray): Backup fitness values for the batches.
                Shape: (poolsize,), dtype: float.
            iteration_state (FuzzingIterationState): The current information for the
                current batch and iteration.

        Returns:
            np.ndarray: The initialised fitness values for the new mutated batches.
                Shape: (poolsize,), dtype: float.
        """
        old_backups[iteration_state.get_batch_pool_writeback_indices()] = 1.0
        return old_backups
