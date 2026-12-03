"""Mutable per-iteration state of the fuzzing loop."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from pydantic import Field

from vexeed.infrastructure.model import Model
from vexeed.utils.mlflow_logger import MLFlowLogger
from vexeed.utils.strict_model import StrictSpec

if TYPE_CHECKING:
    from vexeed.core.pool import SeedPool


class FuzzingIterationState:
    """Encapsulates all mutable state relative to the current batch in the fuzzing loop.

    Acts as a small state machine: a set of internal boolean/None flags in
    ``_state_flags`` track which pieces of information (iteration number,
    batch, coverages, oracle scores, writeback indices, ...) are currently
    up to date. Methods assert on these flags to enforce the correct call
    order used by the campaigns (``campaigns/fuzzing.py`` and
    ``campaigns/best_of_n.py``), and update them as new information becomes
    available each iteration.
    """

    # ------------------------------------------------------------------
    # Nested spec
    # ------------------------------------------------------------------

    class Spec(StrictSpec):
        """Configuration for the FuzzingIterationState object."""

        analytics: bool = Field(
            default=False,
            description=(
                "Whether to track and log additional information like e.g. the seedpool state."
            ),
        )

    # ------------------------------------------------------------------
    # Implementation
    # ------------------------------------------------------------------

    def __init__(
        self,
        spec: FuzzingIterationState.Spec,
        coverage_model: dict,
        pool: SeedPool,
        mlflow_logger: MLFlowLogger,
        model_prediction_parameters,
    ) -> None:
        """Initialises the FuzzingIterationState object.

        Args:
            spec (FuzzingIterationState.Spec): Configuration containing the
                ``analytics`` flag.
            coverage_model (dict): A dictionary mapping coverage instances to their
                associated coverage types.
            pool (SeedPool): The seed pool used in the fuzzing loop.
            mlflow_logger (MLFlowLogger): The MLFlow logger used to record metrics
                and events.
            model_prediction_parameters: General parameters passed to the model for
                prediction.
        """
        # Define flags that guard the valid ordering of state updates.
        # - "in_pre_loop" is None until the iteration counter is initialised.
        # - "iteration_number_set" / "batch_set" are one-time initialisation guards
        #   (they stay True for the whole run).
        # - all remaining flags describe information that is recomputed for every
        #   batch: they are reset in ``update_batch`` and re-set as soon as the
        #   corresponding information becomes available again.
        self._state_flags: dict[str, bool | None] = {
            "in_pre_loop": None,
            "iteration_number_set": False,
            "batch_set": False,
            "iteration_number_up_to_date": None,
            "coverages_up_to_date": None,
            "oracle_scores_up_to_date": None,
            "defected_seeds_replaced": None,
            "writeback_indices_up_to_date": None,
        }

        self._model_prediction_parameters = model_prediction_parameters
        self._coverage_model = coverage_model
        self.analytics = spec.analytics
        self.pool = pool

        # Current values of the state machine. They are initialised here so that
        # reading them (e.g. from the campaigns' error handlers, which log
        # ``current_iteration_number``) can never raise an AttributeError.
        self._current_iteration_number: int = 0
        self._current_batch: np.ndarray | None = None
        self._current_batch_pool_indices: np.ndarray | None = None
        self._current_batch_pool_writeback_indices: np.ndarray | None = None
        self._fitness_values_to_integrate: np.ndarray | None = None

        # current_coverages will be a dictionary consisting of cov_inst, cov_purpose pairs
        # and the current value
        self._current_coverages = {}
        for cov_inst, cov_types in self._coverage_model.items():
            for cov_type in cov_types:
                self._current_coverages[(cov_inst, cov_type)] = None
        # The ff_alias_lookup returns the tuple cov_instance, cov_type to use the alias
        # to get the current value relevant for the ff
        self.ff_alias_lookup = {}
        for cov_instance in self._coverage_model.keys():
            for cov_type, alias in cov_instance.ff_alias.items():
                self.ff_alias_lookup[alias] = (cov_instance, cov_type)
        self.mlflow_logger = mlflow_logger
        self._current_oracle_scores = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def pre_loop(self) -> bool:
        """Whether the fuzzing loop is currently in the pre-loop phase."""
        assert self._state_flags["in_pre_loop"] is not None
        return self._state_flags["in_pre_loop"]

    @property
    def batch_written_back_to_pool(self) -> bool:
        """Whether the current batch has been written back to the pool."""
        assert self._state_flags["batch_set"]
        return bool(self._state_flags["writeback_indices_up_to_date"])

    # ------------------------------------------------------------------
    # Iteration number
    # ------------------------------------------------------------------

    @property
    def current_iteration_number(self) -> int:
        """The current iteration number."""
        return self._current_iteration_number

    def initialize_iteration_number(self, value: int) -> None:
        """Sets the initial value for the current iteration number.

        Args:
            value (int): The initial iteration number. Must be non-positive, as
                negative values indicate the pre-loop phase.

        Raises:
            ValueError: If the iteration number has already been set.
        """
        if not self._state_flags["iteration_number_set"]:
            self._current_iteration_number = value
            assert value <= 0, "Iteration number should be set as negative for the pre loop"
            self._state_flags["in_pre_loop"] = True
            self._state_flags["iteration_number_set"] = True
        else:
            raise ValueError(
                "Iteration number has already been set. And can only been set once."
                "Use the advance_iteration_number function."
            )

    def advance_iteration_number(self) -> None:
        """Increases the current iteration number by one.

        Also flips ``in_pre_loop`` to False once the counter reaches 0, and
        logs a timestamped event for this iteration to MLflow.

        Raises:
            AssertionError: If the current batch has not been updated before calling
                this method.
        """
        # Assert that update is allowed
        assert self._state_flags["batch_set"], (
            "Iteration can only be updated after the batch has been updated"
        )

        # Do the update
        self._current_iteration_number += 1
        # Update the state
        self._state_flags["iteration_number_up_to_date"] = True
        if self._current_iteration_number == 0:
            self._state_flags["in_pre_loop"] = False
        # Logging
        self.mlflow_logger.store_time_value(
            time=str(time.time()),
            event=f"Fuzzing Loop Iteration {self.current_iteration_number}",
        )

    # ------------------------------------------------------------------
    # Current batch
    # ------------------------------------------------------------------

    def initialize_batch(
        self,
        value: np.ndarray,
        batch_pool_indices: np.ndarray,
    ) -> None:
        """Initialises the current batch.

        One-time setup counterpart to ``update_batch``, used to seed the
        state machine before the pre-loop starts.

        Args:
            value (np.ndarray): The batch with fuzzing seeds.
                Shape: (numberBatches, poolBatchSize), dtype: object.
            batch_pool_indices (np.ndarray): The indices of the current batch in the
                seed pool. Shape: (numberBatches,), dtype: int.

        Raises:
            ValueError: If this function is called more than once.
        """
        if not self._state_flags["batch_set"]:
            # Assert that the update is allowed
            assert self._state_flags["iteration_number_set"]
            # Do the update
            self._current_batch = value
            self._current_batch_pool_indices = batch_pool_indices
            # Update the state
            self._state_flags["batch_set"] = True
            self._state_flags["iteration_number_up_to_date"] = False
        else:
            raise ValueError(
                "Cur Batch has already been set. And can only been set once."
                "Use the update_batch function."
            )

    def update_batch(
        self,
        batch: np.ndarray,
        batch_pool_indices: np.ndarray,
    ) -> None:
        """Updates the current batch.

        As a side effect this will log all current information.

        Args:
            batch (np.ndarray): The new current batch of fuzzing seeds.
                Shape: (numberBatches, poolBatchSize), dtype: object.
            batch_pool_indices (np.ndarray): The corresponding indices in the
                seed pool. Shape: (numberBatches,), dtype: int.

        Raises:
            AssertionError: If any control flag is not in a valid state before the update.
        """
        # Assert that update is allowed. During the pre-loop no oracle check and no
        # pool writeback happen, so only the flags that the pre-loop actually
        # maintains (iteration number and coverages) can be verified; outside the
        # pre-loop every flag except "in_pre_loop" and the one-time initialisation
        # guards must be truthy, confirming the previous iteration's cycle
        # (batch -> coverage -> oracle -> writeback) fully completed.
        _one_time_guards = ("in_pre_loop", "iteration_number_set", "batch_set")
        if self._state_flags["in_pre_loop"]:
            assert self._state_flags["iteration_number_up_to_date"], (
                "You are trying to update the batch but iteration_number_up_to_date "
                "is not in a valid state."
            )
            assert self._state_flags["coverages_up_to_date"], (
                "You are trying to update the batch but coverages_up_to_date "
                "is not in a valid state."
            )
        else:
            for key, val in self._state_flags.items():
                if key in _one_time_guards:
                    continue
                else:
                    assert val, f"You are trying to update the batch but {key} in a valid state."
        # As all the information is up to date -> log this iteration
        self._log_iteration()
        # Do the update
        self._current_batch = batch
        self._current_batch_pool_indices = batch_pool_indices
        # Update the state: mark the new batch as current and reset all flags
        # that depend on fresh model output (coverage/oracle/writeback), since
        # they must be recomputed for this new batch.
        self._state_flags["iteration_number_up_to_date"] = False
        self._state_flags["coverages_up_to_date"] = False
        self._state_flags["oracle_scores_up_to_date"] = False
        self._state_flags["defected_seeds_replaced"] = False
        self._state_flags["writeback_indices_up_to_date"] = False

    def get_batch(self) -> np.ndarray:
        """Returns the current batch.

        Returns:
            np.ndarray: The current batch.
                Shape: (numberBatches, poolBatchSize), dtype: object.

        Raises:
            AssertionError: If the current batch has not been set yet.
        """
        assert self._state_flags["batch_set"]
        assert self._current_batch is not None
        return self._current_batch

    def get_batch_as_model_input(self) -> tuple[list[Any], dict[str, Any]]:
        """Returns the current batch as model input.

        Flattens ``self._current_batch`` into a single list of wire-safe rows by calling
        the mandatory ``Resource.to_model_input()`` hook on each seed's current resource.
        This makes the shape modality-agnostic: a row is typically ``{"value": <text or
        encoded image bytes or list thereof>}`` for single-field resources, or
        ``{"col_a": ..., "col_b": ...}`` for multi-field/multi-modal resources (e.g.
        image + caption). ``container.py``/``tasks/predict.py`` interpret these rows
        without any modality-specific knowledge.

        Returns:
            tuple[list[Any], dict[str, Any]]: A tuple ``(data_input, params)`` where
                ``data_input`` is a flattened list of ``seed.current_resource.to_model_input()``
                rows and ``params`` contains model prediction parameters (including
                ``return_activations=True``).

        Raises:
            AssertionError: If the current batch has not been set yet.
        """
        assert self._state_flags["batch_set"]
        assert self._current_batch is not None

        data_input = [
            seed.current_resource.to_model_input()
            for batch in self._current_batch
            for seed in batch
        ]
        return data_input, self._get_prediction_params()

    def _get_prediction_params(self) -> dict[str, Any]:
        """Returns the prediction parameters used for the current batch.

        Kept separate from ``get_batch_as_model_input`` so that callers which only
        need the parameters (e.g. coverage updates) do not have to flatten the whole
        batch into a list first.

        Returns:
            dict[str, Any]: Model prediction parameters including
                ``return_activations=True``.
        """
        return {
            "return_activations": True,
            **self._model_prediction_parameters,
        }

    def get_batch_pool_indices(self) -> np.ndarray:
        """Returns the indices from the seed pool for the current batch.

        Returns:
            np.ndarray: An array of indices.
                Shape: (numberBatches,), dtype: int.

        Raises:
            AssertionError: If the current batch has not been set yet.
        """
        assert self._state_flags["batch_set"]
        assert self._current_batch_pool_indices is not None
        return self._current_batch_pool_indices

    def update_batch_pool_writeback_indices(self, writeback_indices: np.ndarray | None) -> None:
        """Updates the writeback indices.

        These are the indices where the current batch has been inserted back into the
        seed pool. Best-of-N (which never writes back) calls this with ``None``
        purely to satisfy the state machine.

        Args:
            writeback_indices (Optional[np.ndarray]): The indices where the
                current batch has been inserted into the seed pool.
                Shape: (numberBatches,), dtype: int.

        Raises:
            AssertionError: If the current batch or defected seeds have not been
                updated first.
        """
        # Asserts
        assert self._state_flags["batch_set"]
        assert self._state_flags["defected_seeds_replaced"]
        # Update
        self._current_batch_pool_writeback_indices = writeback_indices
        # Update state
        self._state_flags["writeback_indices_up_to_date"] = True

    def get_batch_pool_writeback_indices(self) -> np.ndarray:
        """Returns the indices where the current batch has been written back to the pool.

        Returns:
            np.ndarray: The indices where the current batch has been written back to
                the pool. Shape: (numberBatches,), dtype: int.

        Raises:
            AssertionError: If the writeback indices have not been updated or are None.
        """
        assert self._state_flags["writeback_indices_up_to_date"]
        assert self._current_batch_pool_writeback_indices is not None, "Backwrite indices are None"
        return self._current_batch_pool_writeback_indices

    # ------------------------------------------------------------------
    # Coverages
    # ------------------------------------------------------------------

    def update_coverage_values(
        self,
        activations: list[torch.Tensor] | list[np.ndarray],
        model: Model,
    ) -> None:
        """Updates the coverage values.

        Feeds the model's activations into every configured coverage
        instance and then reads back each instance's current coverage value(s)
        for this iteration.

        Args:
            activations (List[torch.Tensor] | List[np.ndarray]): The activations as
                returned from the model. Shape: list of arrays with varying shapes,
                dtype: float.
            model (Model): The model that the activations came from.

        Raises:
            AssertionError: If the iteration number has not been updated before calling
                this method.
        """
        # Assertions
        assert self._state_flags["batch_set"]
        assert self._state_flags["iteration_number_up_to_date"], (
            "You are updating the coverages. But no new mutated batch has been set."
        )
        # Now update all the coverages
        parameters = self._get_prediction_params()
        for coverage_inst in self._coverage_model.keys():
            coverage_inst.update_activations(
                inp=activations,
                cur_batch=self._current_batch,
                model=model,
                parameters=parameters,
                iteration_nr=self._current_iteration_number,
                model_prediction_parameters=self._model_prediction_parameters,
            )
        for coverage_inst, cov_types in self._coverage_model.items():
            # get the coverages
            for cov_type in cov_types:
                self._current_coverages[(coverage_inst, cov_type)] = coverage_inst.get_coverage(
                    cur_iteration_nr=self.current_iteration_number,
                    cov_type=cov_type,
                )
        # Update set
        self._state_flags["coverages_up_to_date"] = True

    def get_coverage(self, alias: str) -> np.ndarray:
        """Returns the coverage from the current iteration for a given alias.

        Args:
            alias (str): The alias defined in the corresponding fitness function or
                config file.

        Returns:
            np.ndarray: The coverage from the current iteration for the given alias.
                Shape varies, dtype: float.

        Raises:
            AssertionError: If the coverage values have not been updated in the current
                iteration.
        """
        # first check that the current values are retrieved
        assert self._state_flags["coverages_up_to_date"], (
            "You try to retrieve the coverages for the current iteration."
            "However they have not been updated in this iteration."
        )
        return self._current_coverages[self.ff_alias_lookup[alias]]

    # ------------------------------------------------------------------
    # Oracle scores
    # ------------------------------------------------------------------

    def get_oracle_scores(self) -> np.ndarray:
        """Returns the oracle scores.

        Returns:
            np.ndarray: The oracle scores.
                Shape: (numberBatches, poolBatchSize), dtype: float.

        Raises:
            AssertionError: If the oracle scores have not been updated or are None.
        """
        assert self._state_flags["oracle_scores_up_to_date"]
        assert self._current_oracle_scores is not None
        return self._current_oracle_scores

    def update_oracle_scores(self, oracle_scores: np.ndarray) -> None:
        """Saves the oracle scores for the current batch.

        Args:
            oracle_scores (np.ndarray): The scores from the oracle.
                Shape: (numberBatches, poolBatchSize), dtype: float.

        Raises:
            AssertionError: If the iteration number or current batch have not been
                updated first.
        """
        # Assertions
        assert self._state_flags["iteration_number_up_to_date"]
        assert self._state_flags["batch_set"]
        # Update
        self._current_oracle_scores = oracle_scores
        # Update state
        self._state_flags["oracle_scores_up_to_date"] = True

    def replace_defected_seeds(
        self,
        new_updated_batch: np.ndarray,
        fitness_values_to_integrate: np.ndarray,
    ) -> None:
        """Updates the batch by replacing defected seeds with new ones.

        Called after the caller has swapped out any seed that triggered the
        oracle for a fresh backup seed, so subsequent pool updates operate on
        the corrected batch instead of mutating an already-flagged defect.

        Args:
            new_updated_batch (np.ndarray): The new batch with the replaced seeds.
                Shape: (numberBatches, poolBatchSize), dtype: object.
            fitness_values_to_integrate (np.ndarray): The fitness values to integrate
                for the replaced seeds.
                Shape: (numberBatches, poolBatchSize), dtype: float.

        Raises:
            AssertionError: If the oracle scores or current batch have not been
                updated first.
        """
        # Assertions
        assert self._state_flags["oracle_scores_up_to_date"]
        assert self._state_flags["batch_set"]
        self._current_batch = new_updated_batch
        self._fitness_values_to_integrate = fitness_values_to_integrate
        self._state_flags["defected_seeds_replaced"] = True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log_iteration(self) -> None:
        """Logs all information from the current iteration.

        Called from ``update_batch`` right before the batch is overwritten,
        so this always logs the *previous* (now-completed) iteration: its
        coverage values, the seeds that were sent to the model, the oracle
        hit count, and (optionally) the current seed pool state.
        """
        # Log the coverage values for this iteration
        for coverage_inst, cov_types in self._coverage_model.items():
            for cov_type in cov_types:
                self.mlflow_logger.store_coverage_value(
                    iteration_nr=self.current_iteration_number,
                    coverage_value=self._current_coverages[(coverage_inst, cov_type)],
                    coverage_desc=str(coverage_inst) + cov_type,
                )
        # Log the cur batch i.e. the seeds that were sent to the model
        self.mlflow_logger.store_seeds_sent_to_model(
            iteration_sent=self.current_iteration_number,
            seeds_sent=self._current_batch,
        )
        if self._current_oracle_scores is not None:
            self.mlflow_logger.log_metric_to_mlflow(
                key="oracle_1_values",
                value=float(np.sum(self._current_oracle_scores[self._current_oracle_scores == 1])),
                step=self._current_iteration_number,
            )
        if self.analytics:
            self.pool.log_seedpool_state(self.current_iteration_number)
