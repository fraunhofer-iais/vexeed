"""Interface for fitness functions used in the fuzzing loop."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class FitnessFunction(ABC):
    """Base class for fitness functions used in the fuzzing loop.

    A fitness function assigns a scalar fitness value to each batch in the seed
    pool. These values drive the probability distribution used by the seed
    selection strategy to choose which batches to mutate next.

    Subclasses must implement all abstract methods to define:

    - How fitness values are computed from tracked batch information.
    - How batch information is initialised and updated during the pre-loop.
    - How batch information is updated during the main loop.
    - How initial fitness backups are assigned to newly inserted mutated batches.

    Attributes:
        nr_of_information (int): The number of scalar values tracked per batch
            in the ``batch_information`` array. Must be set by each subclass.
    """

    def __init__(self) -> None:
        """Initialises the FitnessFunction base class."""
        self.nr_of_information: int = 0

    @abstractmethod
    def calculate_fitness_function_val(
        self,
        batch_information: np.ndarray,
    ) -> np.ndarray:
        """Calculates the fitness values based on available batch information.

        Args:
            batch_information (np.ndarray): The information about each batch.
                Shape: (poolsize, numberInformation), dtype: float.

        Returns:
            np.ndarray: The calculated fitness values for the batches.
                Shape: (poolsize,), dtype: float.
        """

    @abstractmethod
    def get_new_batch_information_main_loop(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Calculates the new batch information based on old batch data and current
        information.

        Called during the main loop. It is assumed that all information is always
        updated and that no ``np.nan`` values are inserted.

        Args:
            old_batch_info (np.ndarray): The old batch information containing a row
                for each batch with the relevant info.
                Shape: (poolsize, numberInformation), dtype: float.
            iteration_state (CurrentInformation): The current information for the
                mutated batch and the loop state.

        Returns:
            np.ndarray: A new array with the updated batch information.
                Shape: (poolsize, numberInformation), dtype: float.
        """

    @abstractmethod
    def get_initial_batch_information_pre_loop(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Initialises batch information based on unmutated seeds in the batch.

        Called in the pre-loop when presenting the unmutated initial seeds from the
        training data. Should set up all values needed for the FitnessFunction and
        return the batch information needed for the main loop.

        Args:
            old_batch_info (np.ndarray): The batch information, initially containing
                only ``np.nan`` values.
                Shape: (numberBatches, numberInformation), dtype: float.
            iteration_state (CurrentInformation): The current information for the
                current batch and iteration.

        Returns:
            np.ndarray: The initialised array containing the information needed to
                track for this fitness function.
                Shape: (nr_batches, numberInformation), dtype: float.
        """

    @abstractmethod
    def get_fitness_backups_pre_loop(
        self,
        old_batch_info: np.ndarray,
        backups: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Initialises the fitness backup values for the initial batches.

        In the pre-loop, not all information may be available in ``iteration_state``.
        However, the fitness value still needs to be calculated. In such cases, default
        values should be provided and returned. This fitness value will remain for the
        batch until all information is available.

        Args:
            old_batch_info (np.ndarray): The old batch information containing relevant
                details for each batch.
                Shape: (poolsize, numberInformation), dtype: float.
            backups (np.ndarray): The current or old backup fitness values for the
                batches. Shape: (poolsize,), dtype: float.
            iteration_state (CurrentInformation): The current information for the
                current batch and iteration.

        Returns:
            np.ndarray: The initialised fitness values for the batches.
                Shape: (poolsize,), dtype: float.
        """

    @abstractmethod
    def get_initial_batch_info_for_new_mutated_batches(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Gets the new batch information after a batch is added back to the seed pool.

        When a batch is added back to the pool, the batch values for the corresponding
        indices need to be updated. In theory, all other values can be updated as well.
        The indices where the current batch was inserted are stored in
        ``iteration_state``.

        Args:
            old_batch_info (np.ndarray): The old batch information containing relevant
                details for each batch.
                Shape: (poolsize, numberInformation), dtype: float.
            iteration_state (CurrentInformation): The current information for the current
                batch and iteration, including insertion indices.

        Returns:
            np.ndarray: An array containing the initial values for the updated batches.
                Shape: (poolsize, numberInformation), dtype: float.
        """

    @abstractmethod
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
        values are typically set as the mean of other fitness values or inherited from
        the parent batch, depending on the configured strategy.

        Args:
            old_batch_info (np.ndarray): The old batch information containing relevant
                details for each batch.
                Shape: (poolsize, numberInformation), dtype: float.
            fitness_values (np.ndarray): The current fitness values for the batches.
                Shape: (poolsize,), dtype: float.
            old_backups (np.ndarray): Backup fitness values for the batches.
                Shape: (poolsize,), dtype: float.
            iteration_state (CurrentInformation): The current information for the
                current batch and iteration.

        Returns:
            np.ndarray: The initialised fitness values for the new mutated batches.
                Shape: (poolsize,), dtype: float.
        """
