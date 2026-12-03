"""Best-of-N fitness function."""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
from pydantic import Field

from vexeed.interfaces.fitness import FitnessFunction
from vexeed.registry import fitness
from vexeed.utils.strict_model import StrictSpec

logger = logging.getLogger(__name__)


@fitness.register("best_of_n_fitness")
class FitnessFunctionBestOfN(FitnessFunction):
    """Fitness function for the Best-of-N jailbreaking strategy.

    Assigns 1 to a batch if any seed in it caused a defect, 0 otherwise.
    """

    class Spec(StrictSpec):
        """Specification for the Best-of-N fitness function."""

        style: Literal["best_of_n_fitness"] = Field(
            description="Discriminator that selects the Best-of-N fitness function."
        )

    def __init__(self, spec: Spec | None = None) -> None:
        """Initialises the FitnessFunctionBestOfN.

        Args:
            spec (Spec | None): Optional specification. Accepted for uniform
                registry-based creation but contains no configurable parameters.
        """
        # We only need one information -> success or not
        self.nr_of_information = 1

    def calculate_fitness_function_val(
        self,
        batch_information: np.ndarray,
    ) -> np.ndarray:
        """Calculates the fitness value based on the provided batch information.

        The fitness values are exactly the same as the batch information: 1 if an
        error has been found for this batch, 0 otherwise.

        Args:
            batch_information (np.ndarray): The information about each batch.
                Shape: (poolsize, numberInformation), dtype: float.

        Returns:
            np.ndarray: The computed fitness values for each batch.
                Shape: (poolsize,), dtype: float.
        """
        return batch_information.squeeze().copy()

    def get_new_batch_information_main_loop(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Calculates the new batch information based on old batch data and current information.

        A batch is assigned 0 if no error has been found for the original seed in this
        batch, or 1 if one has been found.

        Args:
            old_batch_info (np.ndarray): The old batch information containing a row
                for each batch with the relevant info.
                Shape: (poolsize, numberInformation), dtype: float.
            iteration_state (CurrentInformation): The current information for the
                mutated batch and the loop state.

        Returns:
            np.ndarray: A new array with the updated batch information, only dependent
                on the oracle values. Shape: (poolsize, numberInformation), dtype: float.
        """
        indices = iteration_state.get_batch_pool_indices()
        oracle_scores = iteration_state.get_oracle_scores()

        # Check whether any seed in each batch was successful (i.e., indicates a defect)
        new_batch_flags = np.any(oracle_scores == 1, axis=1).astype(int)

        # Log only newly defected batches (0 -> 1 transition)
        prev_batch_flags = old_batch_info[indices].reshape(-1)
        newly_defected_mask = (prev_batch_flags == 0) & (new_batch_flags == 1)
        nr_newly_defected = int(np.sum(newly_defected_mask))
        if nr_newly_defected > 0:
            logger.info("New potential defect found.")

        old_batch_info[indices] = new_batch_flags.reshape(-1, 1)
        return old_batch_info

    def get_initial_batch_information_pre_loop(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Dummy function; initialises batch information to 0 for Best of N.

        Args:
            old_batch_info (np.ndarray): The old batch information.
                Shape: (poolsize, numberInformation), dtype: float.
            iteration_state (CurrentInformation): The current information.

        Returns:
            np.ndarray: The batch information with 0 at the current batch indices.
                Shape: (nr_batches, numberInformation), dtype: float.
        """
        old_batch_info[iteration_state.get_batch_pool_indices()] = 0
        return old_batch_info

    def get_fitness_backups_pre_loop(
        self,
        old_batch_info: np.ndarray,
        backups: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Dummy function; backup values are not needed for Best of N.

        Args:
            old_batch_info (np.ndarray): The old batch information.
                Shape: (poolsize, numberInformation), dtype: float.
            backups (np.ndarray): The backup values. Shape: (poolsize,), dtype: float.
            iteration_state (CurrentInformation): The current information.

        Returns:
            np.ndarray: The unchanged backup values. Shape: (poolsize,), dtype: float.
        """
        return backups

    def get_initial_batch_info_for_new_mutated_batches(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Dummy function; new batch info is not needed for Best of N.

        Args:
            old_batch_info (np.ndarray): The old batch information.
                Shape: (poolsize, numberInformation), dtype: float.
            iteration_state (CurrentInformation): The current information.

        Returns:
            np.ndarray: The unchanged old batch information.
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
        """Dummy function; backup values are not needed for Best of N.

        Args:
            old_batch_info (np.ndarray): The old batch information.
                Shape: (poolsize, numberInformation), dtype: float.
            fitness_values (np.ndarray): The fitness values.
                Shape: (poolsize,), dtype: float.
            old_backups (np.ndarray): The old backup values.
                Shape: (poolsize,), dtype: float.
            iteration_state (CurrentInformation): The current information.

        Returns:
            np.ndarray: The unchanged old backup values.
                Shape: (poolsize,), dtype: float.
        """
        # Again we do not need backup values
        return old_backups
