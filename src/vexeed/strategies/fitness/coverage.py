"""Coverage-based fitness function."""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
from pydantic import Field, model_validator
from sklearn.preprocessing import MinMaxScaler

from vexeed.interfaces.fitness import FitnessFunction
from vexeed.registry import fitness
from vexeed.utils.custom_exceptions import ConfigurationError
from vexeed.utils.strict_model import StrictSpec


@fitness.register("coverage")
class FitnessFunctionCoverage(FitnessFunction):
    """Calculates a fitness value that is only based on coverage."""

    class Spec(StrictSpec):
        """Specification for the coverage-based fitness function."""

        style: Literal["coverage"] = Field(
            description="Discriminator that selects the coverage-based fitness function."
        )
        nr_last_batch_for_scaling: int = Field(
            description="Rolling window size used to fit the MinMaxScaler on recent coverage values.",
            ge=1,
        )
        step_until_equalized: int | None = Field(
            default=None,
            description=(
                "If set, enables an equalization factor that gradually converges all "
                "fitness values toward the mean over this many steps."
            ),
        )
        new_batches_ff_strategy: str = Field(
            description=(
                "Strategy for assigning initial fitness to newly inserted batches. "
                "One of: 'mean', 'inherit'."
            )
        )
        inheritance_weight: float | None = Field(
            default=None,
            description=(
                "Multiplier applied to the parent batch's fitness when strategy is 'inherit'."
            ),
        )

        @model_validator(mode="after")
        def validate_inherit_requires_weight(self):
            """Ensures ``inheritance_weight`` is set when the strategy is ``inherit``."""
            if self.new_batches_ff_strategy == "inherit" and self.inheritance_weight is None:
                raise ValueError(
                    "fitness_function.inheritance_weight must be set when "
                    "new_batches_ff_strategy is 'inherit'."
                )
            return self

    def __init__(self, spec: Spec) -> None:
        """Initialises the FitnessFunctionCoverage.

        Args:
            spec (Spec): The specification for this fitness function, including
                scaling history length, equalisation settings, and inheritance strategy.
        """
        self.nr_of_information = 2
        self.last_cov_values = np.full(
            shape=spec.nr_last_batch_for_scaling, fill_value=np.nan, dtype=float
        )
        # Initialize the scaler, set clip=True to clip to 0 and 1 if out of seen data
        self._cov_scaler = MinMaxScaler(clip=True)

        if spec.step_until_equalized is not None:
            self._equalize = True
            self._step_until_equalized = spec.step_until_equalized
        else:
            self._equalize = False
        self._new_batches_ff_strategy = spec.new_batches_ff_strategy
        self._inheritance_weight = spec.inheritance_weight

    def calculate_fitness_function_val(
        self,
        batch_information: np.ndarray,
    ) -> np.ndarray:
        """Calculates the fitness value based on the provided batch information.

        The batch information includes:

        1. The scaled coverage values for the batch.
        2. The number of steps elapsed since the last update of this batch.

        The final fitness value is determined primarily by the coverage values, adjusted
        to reflect the mean coverage based on the elapsed steps. Non-NaN results are
        floored by ``np.finfo(float).eps`` so that the weakest batch (which the
        ``MinMaxScaler`` maps to exactly ``0.0``) never receives zero selection
        probability and cannot propagate a zero backup to its offspring under the
        ``inherit`` strategy.

        Args:
            batch_information (np.ndarray): The information about each batch.
                Shape: (poolsize, numberInformation), dtype: float.

        Returns:
            np.ndarray: The computed fitness values for each batch. If not all
                information is available for a given batch, ``np.nan`` is assigned.
                Shape: (poolsize,), dtype: float.
        """
        # First get the mean of the current coverage_values
        cov_scaled = batch_information[:, 0]
        # If all the values in cov_scaled are np.nan -> the mean will return np.nan and then the
        # whole function will return nan -> this is correct and should change right after the pre
        # loop -> so the warning will be ignored here
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            mean_cov_scaled = np.nanmean(cov_scaled)
        # equalize factor: time_till_last_update / step_until_equalized
        if self._equalize:
            equalize_factor = np.clip(
                (batch_information[:, 1] / self._step_until_equalized), None, 1
            )
        else:
            equalize_factor = 0
        fitness = cov_scaled + (mean_cov_scaled - cov_scaled) * equalize_factor
        # Floor non-NaN values by eps to avoid absorbing-zero fitness (NaN preserved).
        return np.where(np.isnan(fitness), fitness, np.maximum(fitness, 1e-6))

    def get_new_batch_information_main_loop(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Calculates the new batch information based on old batch data and current information.

        Called during the main loop. It is assumed that this function will always update
        all information and that no ``np.nan`` values are inserted.

        Args:
            old_batch_info (np.ndarray): The old batch information containing a row
                for each batch with the relevant info.
                Shape: (poolsize, numberInformation), dtype: float.
            iteration_state (CurrentInformation): The current information for the
                mutated batch and the loop state.

        Returns:
            np.ndarray: A new array with the updated batch information, consisting of
                the scaled coverage values and the elapsed steps since the last update.
                Shape: (poolsize, numberInformation), dtype: float.

        Raises:
            ConfigurationError: If the ``ffCoverage`` alias cannot be found in
                ``iteration_state``.
        """
        # Update the coverage; get the correct coverage
        try:
            new_coverages = iteration_state.get_coverage(alias="ffCoverage")
        except Exception:
            raise ConfigurationError(
                "The fitness function cannot find the alias that should be"
                " defined for this fitness function. Make sure to define the alias ffCoverage for"
                " the coverage that you want to use with this fitness function."
            )
        # Update the scaler
        self._track_cov_value(new_coverages)
        new_coverages = self._cov_scaler.transform(new_coverages.reshape(-1, 1)).reshape(-1)

        # Compute the scaled coverages and update for the current indices
        old_batch_info[iteration_state.get_batch_pool_indices(), 0] = new_coverages
        # Update the time till last update:
        # update for the current batches is now (0) -> for every other increase by 1
        old_batch_info[:, 1] += 1
        old_batch_info[iteration_state.get_batch_pool_indices(), 1] = 0
        return old_batch_info

    def _track_cov_value(self, cov_values: np.ndarray) -> None:
        """Keeps track of the last coverage values for using the MinMaxScaler.

        Args:
            cov_values (np.ndarray): The coverage values to track.
                Shape: (numberBatches,), dtype: float.
        """
        # Shift the values in the np array and insert the value in the first position
        self.last_cov_values = np.roll(self.last_cov_values, cov_values.shape[0])
        self.last_cov_values[0 : cov_values.shape[0]] = cov_values
        # Re-fit the scaler because the values might have changed
        self._cov_scaler.fit(self.last_cov_values.reshape(-1, 1))

    def get_initial_batch_information_pre_loop(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Initialises the batch information with ``np.nan`` values.

        No information is available yet, but this function initialises the coverage
        scaler using the pre-loop activations.

        Args:
            old_batch_info (np.ndarray): The batch information, initially containing
                only ``np.nan`` values.
                Shape: (poolsize, numberInformation), dtype: float.
            iteration_state (CurrentInformation): The current information for the
                current batch and iteration.

        Returns:
            np.ndarray: An array containing ``np.nan``.
                Shape: (poolsize, numberInformation), dtype: float.

        Raises:
            ConfigurationError: If the ``ffCoverage`` alias cannot be found in
                ``iteration_state``.
        """
        # Initialize the scaler
        try:
            new_coverages = iteration_state.get_coverage(alias="ffCoverage")
        except Exception:
            raise ConfigurationError(
                "The fitness function cannot find the alias that should be"
                " defined for this fitness function. Make sure to define the alias ffCoverage for"
                " the coverage that you want to use with this fitness function."
            )
        self._track_cov_value(new_coverages)
        # We do not have any information on coverage; just return np.nan
        return old_batch_info

    def get_fitness_backups_pre_loop(
        self,
        old_batch_info: np.ndarray,
        backups: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Initialises the fitness backup values with a constant value of 1.

        Setting all initial backups to 1 (the maximum fitness value) ensures each
        batch is very likely to be chosen at least once for mutation.

        Args:
            old_batch_info (np.ndarray): The old batch information containing relevant
                details for each batch. Shape: (poolsize, numberInformation), dtype: float.
            backups (np.ndarray): The current or old backup fitness values for the
                batches. Shape: (poolsize,), dtype: float.
            iteration_state (CurrentInformation): The current information for the
                current batch and iteration.

        Returns:
            np.ndarray: The updated backups where 1 is inserted at the indices of the
                current batch. Shape: (poolsize,), dtype: float.
        """
        seedpool_indices = iteration_state.get_batch_pool_indices()
        backups[seedpool_indices] = np.ones(seedpool_indices.shape[0], dtype=float)
        return backups

    def get_initial_batch_info_for_new_mutated_batches(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Sets the new batch information after a batch is added back to the pool as ``np.nan``.

        Args:
            old_batch_info (np.ndarray): The old batch information containing relevant
                details for each batch. Shape: (poolsize, numberInformation), dtype: float.
            iteration_state (CurrentInformation): The current information for the current
                batch and iteration, including insertion indices.

        Returns:
            np.ndarray: An array with ``np.nan`` at the backwrite indices.
                Shape: (poolsize, numberInformation), dtype: float.
        """
        backwrite_indices = iteration_state.get_batch_pool_writeback_indices()
        old_batch_info[backwrite_indices] = np.full(
            shape=(len(backwrite_indices), self.nr_of_information), fill_value=np.nan
        )
        return old_batch_info

    def get_fitness_backups_for_new_mutated_batches(
        self,
        old_batch_info: np.ndarray,
        fitness_values: np.ndarray,
        old_backups: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Initialises the fitness values for new mutated batches.

        The initial fitness values are not computed from batch information because no
        information is available yet. Initial values are set as either the mean of the
        other fitness values or inherited from the parent batch.

        Args:
            old_batch_info (np.ndarray): The old batch information containing relevant
                details for each batch. Shape: (poolsize, numberInformation), dtype: float.
            fitness_values (np.ndarray): The current fitness values for the batches.
                Shape: (poolsize,), dtype: float.
            old_backups (np.ndarray): Backup fitness values for the batches.
                Shape: (poolsize,), dtype: float.
            iteration_state (CurrentInformation): The current information for the
                current batch and iteration.

        Returns:
            np.ndarray: The initialised fitness values for the new mutated batches.
                Shape: (poolsize,), dtype: float.

        Raises:
            NotImplementedError: If the configured ``new_batches_ff_strategy`` is
                not implemented.
        """
        if self._new_batches_ff_strategy == "mean":
            mean_ff_value = np.nanmean(fitness_values)
            old_backups[iteration_state.get_batch_pool_writeback_indices()] = mean_ff_value
            return old_backups
        elif self._new_batches_ff_strategy == "inherit":
            backwrite_indices = iteration_state.get_batch_pool_writeback_indices()
            cur_batches_ff_vals = fitness_values[iteration_state.get_batch_pool_indices()]
            assert self._inheritance_weight is not None
            # Truncate parent fitness values to match the number of slots actually written back.
            # Floor by eps so a zero-fitness parent cannot propagate an absorbing zero backup.
            old_backups[backwrite_indices] = np.maximum(
                cur_batches_ff_vals[: len(backwrite_indices)] * self._inheritance_weight,
                np.finfo(float).eps,
            )
            return old_backups
        else:
            raise NotImplementedError(f"{self._new_batches_ff_strategy} is not implemented here.")
