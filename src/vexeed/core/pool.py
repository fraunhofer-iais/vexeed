"""Seed pool storage and management for fuzzing/Best-of-N campaigns.

The ``SeedPool`` holds a fixed-size 2D grid of ``FuzzingSeed`` batches
("slots"), tracks per-slot fitness information via a pluggable
``FitnessFunction``, and provides the operations campaigns need each
iteration: updating batch info after model calls, inserting new mutated
batches (replacing the weakest incumbents), and drawing backup seeds when a
defect is found. It also maintains a set of CSV logs (seed registry,
iteration events, pool snapshots) used by the Streamlit-based results viewer.
"""

from __future__ import annotations

import csv
import os
from collections import Counter
from collections.abc import Iterator
from typing import Annotated

import numpy as np
from pydantic import Field, model_validator

import vexeed.registry as registry
from vexeed.core.iteration_state import FuzzingIterationState
from vexeed.core.seed import FuzzingSeed
from vexeed.infrastructure.model import Model
from vexeed.interfaces.fitness import FitnessFunction
from vexeed.interfaces.seed_initializer import SeedPopulationBuilderSpec
from vexeed.store.base import DataSpec, DataStore
from vexeed.utils.mlflow_logger import MLFlowLogger
from vexeed.utils.strict_model import StrictSpec


class SeedPool:
    """Storage for FuzzingSeeds.

    The pool is organised as a 2D grid of shape ``(max_size, pool_batch_size)``
    where each row is a "slot" holding one batch of seeds. Slots are filled
    from the initial seed population and, during fuzzing, are progressively
    replaced by newly mutated batches (weakest-fitness slots first). Best-of-N
    campaigns use the pool purely as fixed storage and never call
    ``add_to_pool``.

    In addition to seed storage, the pool tracks per-slot fitness information
    (delegated to a ``FitnessFunction``) and writes several CSV logs to the
    MLflow run's output directory for downstream inspection/visualisation.
    """

    # ------------------------------------------------------------------
    # Nested Specs
    # ------------------------------------------------------------------

    class Spec(StrictSpec):
        """Configuration for constructing a ``SeedPool``."""

        data_spec: DataSpec = Field(
            description="Data used to create the initial seeds for the pool."
        )
        seed_initialization: Annotated[
            SeedPopulationBuilderSpec, registry.seed_population_builder.union
        ] = Field(description="Builder strategy that constructs the initial seed population.")
        initial_pool_size: int = Field(description="Number of seeds initially in the pool.", gt=0)
        pool_batch_size: int = Field(description="Size of batches in the pool.", gt=0)
        max_pool_size: int = Field(description="Maximum number of seeds in the pool.", gt=0)
        history_depth: int = Field(
            default=1,
            description="Length of mutation history each FuzzingSeed retains.",
            ge=1,
        )
        nr_considered_for_removal: int = Field(
            description="Number of batches evaluated for potential removal when adding "
            "new batches to the pool.",
            gt=0,
        )

        @model_validator(mode="after")
        def validate_pool_size_divisibility(self):
            """Ensures the initial pool can be evenly split into batches."""
            if self.initial_pool_size % self.pool_batch_size != 0:
                raise ValueError(
                    f"initial_pool_size ({self.initial_pool_size}) must be divisible "
                    f"by pool_batch_size ({self.pool_batch_size})"
                )
            return self

        @model_validator(mode="after")
        def validate_max_pool_size(self):
            """Ensures the pool can never shrink below its initial size."""
            if self.max_pool_size < self.initial_pool_size:
                raise ValueError(
                    f"max_pool_size ({self.max_pool_size}) must be >= "
                    f"initial_pool_size ({self.initial_pool_size})"
                )
            return self

        @model_validator(mode="after")
        def validate_nr_considered_for_removal(self):
            """Ensures the removal-candidate count never exceeds the pool's batch capacity."""
            max_batches = self.max_pool_size // self.pool_batch_size
            if self.nr_considered_for_removal > max_batches:
                raise ValueError(
                    f"nr_considered_for_removal ({self.nr_considered_for_removal}) must be <= "
                    f"max batches in pool ({max_batches})"
                )
            return self

    # ------------------------------------------------------------------
    # __init__
    # ------------------------------------------------------------------

    def __init__(
        self,
        spec: SeedPool.Spec,
        fitness_function: FitnessFunction,
        model: Model,
        data_store: DataStore,
        random_seed: int,
        mlflow_logger: MLFlowLogger,
        model_prediction_parameters: dict,
    ) -> None:
        """Creates an empty seed pool.

        Args:
            spec (SeedPool.Spec): The specifications for the seed pool.
            fitness_function (FitnessFunction): The fitness function that assigns
                fitness values to the seeds in the pool.
            model (Model): The model used for fuzzing.
            data_store (DataStore): The data store used to fetch initial seed data.
            random_seed (int): The random seed for reproducibility.
            mlflow_logger (MLFlowLogger): The logger instance.
            model_prediction_parameters (dict): Parameters passed to the model
                during prediction.
        """
        self.mlflow_logger = mlflow_logger
        self.fitness_function = fitness_function
        self.pool_batchsize = spec.pool_batch_size
        # The pool stores batches (slots), not individual seeds.
        # max_size = max individual seeds ÷ batch_size  (e.g. 512 ÷ 4 = 128 slots).
        self.max_size = spec.max_pool_size // self.pool_batchsize
        self.nr_considered_for_removal = spec.nr_considered_for_removal
        self.rng = np.random.default_rng(random_seed)
        # the pool is a 2d each row containing the batch
        self.pool = np.empty((self.max_size, self.pool_batchsize), dtype=object)
        self.history_depth = spec.history_depth
        # Set by OverMutationTermination if configured; None means no limit
        self.max_mutations_per_seed: int | None = None

        # Create array to store the batch informaiton
        self.pool_batch_infos = np.full(
            shape=(self.max_size, self.fitness_function.nr_of_information),
            fill_value=np.nan,
            dtype=float,
        )
        # These values will be used to store backup values that will be used as fitness values in
        # the case that the fitness value cannot be computed by the fitness function nan value

        self.pool_fitness_backups_vals = np.full(
            shape=self.max_size, fill_value=np.nan, dtype=float
        )

        # Init the fitness values
        self.fitness_vals = np.full(shape=self.max_size, fill_value=np.nan, dtype=float)
        self.fitness_probabilities = np.full(shape=self.max_size, fill_value=np.nan, dtype=float)

        # Build the initial seed population via the registry-resolved builder.
        selector = registry.seed_population_builder.create(
            spec.seed_initialization,
            model=model,
            data_store=data_store,
            random_seed=spec.seed_initialization.random_seed,
            data_spec=spec.data_spec,
            model_prediction_parameters=model_prediction_parameters,
        )
        self.initial_seeds = selector.create_initial_seeds(
            nr_of_seeds_to_create=spec.initial_pool_size,
            mutation_history_depth=spec.history_depth,
            batchsize_to_create=spec.pool_batch_size,
        )

        # The initial seeds
        self._add_initial_seeds_to_pool(initial_seeds=self.initial_seeds)

        # Maps id(resource) → small deterministic integer, 0..n-1
        self._origin_resource_to_number: dict[int, int] = {}
        # Maps id(resource) → (resource, label). A dict keyed on identity dedups in
        # O(1) and preserves insertion order, and it uses the *same* notion of
        # "same original" as _origin_resource_to_number. Identity matters here
        # because get_backup_value reads ``tpl[0].offspring_count``, i.e. it relies
        # on the shared resource object whose counter is actually incremented.
        self._originals_by_id: dict[int, tuple[object, str | None]] = {}

        # Single pass over the pool: stamp lineage/location metadata and collect the
        # distinct original (resource, label) pairs. Iterating the pool rather than
        # ``initial_seeds`` skips None holes for free (both hold the same objects).
        for slot, pos, seed in self._iter_pool_seeds():
            self._assign_location_if_unset(seed, iteration=-1, slot=slot, position=pos)
            self._originals_by_id.setdefault(
                id(seed.origin_resource), (seed.origin_resource, seed.label)
            )

        self.original_resources_and_labels = list(self._originals_by_id.values())

        # ---------- seedpool logging setup ----------
        self._seedpool_dir = os.path.join(self.mlflow_logger.output_path, "seedpool")
        os.makedirs(self._seedpool_dir, exist_ok=True)
        self._registry_path = os.path.join(self._seedpool_dir, "seeds_registry.csv")
        self._events_path = os.path.join(self._seedpool_dir, "iteration_events.csv")
        self._snapshots_path = os.path.join(self._seedpool_dir, "pool_snapshots.csv")
        self._registered_display_ids: set[str] = set()

        # Register every initial seed and snapshot the starting pool at iteration -1
        self._register_pool_seeds(created_iteration=-1)
        self._log_pool_snapshot(iteration_nr=-1)

    # ------------------------------------------------------------------
    # Iteration helper
    # ------------------------------------------------------------------

    def _iter_pool_seeds(self) -> Iterator[tuple[int, int, FuzzingSeed]]:
        """Yields ``(slot, position, seed)`` for every non-empty cell in the pool.

        Makes no assumption that batches are left-packed, so seeds after a hole
        are still visited.

        Yields:
            Tuple[int, int, FuzzingSeed]: Row index, column index and the seed.
        """
        for slot, batch in enumerate(self.pool):
            for pos, seed in enumerate(batch):
                if seed is not None:
                    yield slot, pos, seed

    def get_diversity_count(self) -> int:
        """Returns the number of distinct original seeds currently in the pool.

        Used by :class:`termination.PoolDiversityTermination` to decide
        whether the campaign should stop due to lost diversity.

        Returns:
            int: Count of distinct original resource objects across all
                non-None seeds in the pool.
        """
        nr_diverse, _ = self._get_diverse_original_resource_information_for_current_pool()
        return nr_diverse

    def all_seeds_overmutated(self) -> bool:
        """Returns True when ``max_mutations_per_seed`` is set and every seed
        currently in the pool has exceeded that mutation limit.

        The count is the number of semantic-changing mutations in the lineage,
        i.e. ``_mutation_type_count`` with ``IdentityBackupMutation`` entries
        excluded (failed / reversed mutations don't count).

        Empty pool slots are ignored. If the pool happens to be completely
        empty, the campaign should not stop on this criterion, so we return
        False.

        Returns:
            bool: True if the campaign should stop due to over-mutation,
                False otherwise.
        """
        if self.max_mutations_per_seed is None:
            return False

        any_seed_seen = False
        for _, _, seed in self._iter_pool_seeds():
            # At least one valid seed exists in the pool
            any_seed_seen = True
            # If any seed has not yet exceeded the mutation limit,
            # the pool is not fully over-mutated — early exit
            if self._semantic_mutation_count(seed) <= self.max_mutations_per_seed:
                return False
        # True only if we found at least one seed and ALL of them exceeded the limit;
        # False if the pool is completely empty (no seeds to evaluate)
        return any_seed_seen

    def _add_initial_seeds_to_pool(
        self,
        initial_seeds: np.ndarray,
    ) -> None:
        """Adds initial seeds to the pool without updating batch information.

        Args:
            initial_seeds (np.ndarray): The initial seeds to be placed into batches
                inside the pool. Shape: (nrInitialBatches, poolBatchSize), dtype: object.
        """
        # Add them to the pool
        self.pool[0 : initial_seeds.shape[0],] = initial_seeds

    def update_batch_from_iteration_state(
        self,
        iteration_state: FuzzingIterationState,
    ) -> None:
        """Updates the chosen batches with information received from the model.

        Also recalculates the fitness values and fitness probabilities. Behaviour
        depends on the current state of ``iteration_state``:

        - Pre-loop: initialises batch info and backup fitness values.
        - Main loop (before backwrite): computes new batch information.
        - Main loop (after backwrite): initialises info for newly inserted batches

          and updates backup fitness values.

        Args:
            iteration_state (CurrentInformation): The current information for the
                batch and iteration.

        Raises:
            RuntimeError: If called in an unexpected state.
        """
        # Behaviour depends based on the state of cur information -> in all situations we have to
        # compute the batch information and update the fitness values accordingly

        # 1st case: Pre Loop
        if iteration_state.pre_loop:
            self.pool_batch_infos = self.fitness_function.get_initial_batch_information_pre_loop(
                old_batch_info=self.pool_batch_infos, iteration_state=iteration_state
            )
            self.pool_fitness_backups_vals = self.fitness_function.get_fitness_backups_pre_loop(
                old_batch_info=self.pool_batch_infos,
                backups=self.pool_fitness_backups_vals,
                iteration_state=iteration_state,
            )

        # 2nd case: Main Loop before batch was added back to the seedpool
        elif (not iteration_state.pre_loop) and (not iteration_state.batch_written_back_to_pool):
            # In this update step all information should be available to be computed so there is
            # no need to update backup values
            self.pool_batch_infos = self.fitness_function.get_new_batch_information_main_loop(
                old_batch_info=self.pool_batch_infos, iteration_state=iteration_state
            )
        # 3rd case: Main Loop after the batch was added back to the seedpool
        elif (not iteration_state.pre_loop) and (iteration_state.batch_written_back_to_pool):
            # In this case we need to update the batch information (especially for the values that
            # have been inserted back to the pool)
            # And we also need to update the fitness backups as the iteration_state will not be
            # complete to update the fitness values
            self.pool_batch_infos = (
                self.fitness_function.get_initial_batch_info_for_new_mutated_batches(
                    old_batch_info=self.pool_batch_infos, iteration_state=iteration_state
                )
            )
            self.pool_fitness_backups_vals = (
                self.fitness_function.get_fitness_backups_for_new_mutated_batches(
                    old_batch_info=self.pool_batch_infos,
                    fitness_values=self.fitness_vals,
                    old_backups=self.pool_fitness_backups_vals,
                    iteration_state=iteration_state,
                )
            )
        else:
            raise RuntimeError("The update batch information was called in the wrong place")

        self.fitness_vals = self.fitness_function.calculate_fitness_function_val(
            self.pool_batch_infos
        )
        # Now for all values that are np.nan -> overwrite with the backup values
        self.fitness_vals[np.isnan(self.fitness_vals)] = self.pool_fitness_backups_vals[
            np.isnan(self.fitness_vals)
        ]

        # Compute probabilities. NaN → 0 for empty/uninitialized slots.
        fitness_vals = np.nan_to_num(self.fitness_vals, copy=True)
        # Zero out over-mutated slots so they cannot be selected
        total = np.sum(fitness_vals)
        if total == 0:
            self.fitness_probabilities = np.zeros_like(fitness_vals)
        else:
            self.fitness_probabilities = fitness_vals / total

    def add_to_pool(
        self,
        iteration_state: FuzzingIterationState,
    ) -> np.ndarray:
        """Inserts the current mutated batches into the pool, replacing the weakest incumbents.

        ## Replacement Strategy

        Candidate slots for replacement are pre-identified by ``_get_n_weakest_indices``,
        which excludes over-mutated slots and treats empty (NaN fitness) slots as weakest.
        Replacement then proceeds in two phases:

        1. **Empty slots first**: NaN-fitness (unfilled) slots are always overwritten first
        since they hold no value.
        2. **Inverse-fitness weighted sampling**: if more slots are still needed after
        filling empty ones, remaining candidates are sampled with probability
        inversely proportional to fitness — weaker batches are more likely to be replaced,
        giving relatively stronger incumbents a degree of protection.

        If the number of candidates is already ≤ ``batches_to_add``, all candidates
        are used directly without any sampling.

        Args:
            iteration_state (CurrentInformation): Holds the current mutated batch and
                iteration metadata. Updated in-place with the pool indices where
                batches were written back.

        Returns:
            np.ndarray: Pool indices where the new batches were inserted.
                Shape: (n_inserted,), dtype: int.

        Raises:
            AssertionError: If ``nr_considered_for_removal`` is less than the number
                of batches to add. Check the ``nr_considered_for_removal`` parameter
                in ``config.yml``.
        """
        # Determine how many new mutated batches need to be inserted this iteration.
        batches_to_add = iteration_state.get_batch().shape[0]

        # Identify the nr_considered_for_removal weakest slots as replacement candidates.
        # NaN (empty) slots are treated as weakest; over-mutated slots are fully excluded.
        indices_to_draw_from = self._get_n_weakest_indices(self.nr_considered_for_removal)

        # --- Determine which candidate slots to actually overwrite ---

        if len(indices_to_draw_from) <= batches_to_add:
            # Fewer (or equal) candidates than batches to insert — use all candidates directly,
            # no selection step needed.
            indices_to_update = indices_to_draw_from
        else:
            # More candidates than batches to insert — must select a subset of size
            # `batches_to_add` from the weak candidates.
            indices_to_update = []

            # Retrieve the fitness values of the candidate slots for selection.
            fitness_values_for_drawing = self.fitness_vals[indices_to_draw_from]

            # --- Phase 1: Prioritise empty (NaN fitness) slots ---
            # Empty slots are always replaced first as they contribute nothing to the pool.
            none_indices = np.where(np.isnan(fitness_values_for_drawing))
            indices_to_update.extend(indices_to_draw_from[none_indices].tolist())

            if len(indices_to_update) >= batches_to_add:
                # Empty slots alone are sufficient — trim to the exact number needed.
                indices_to_update = indices_to_update[:batches_to_add]
            else:
                # --- Phase 2: Inverse-fitness weighted sampling for remaining slots ---
                # Remove the already-selected empty slots from the candidate pool.
                indices_to_draw_from = np.delete(indices_to_draw_from, none_indices)
                fitness_values_for_drawing = np.delete(fitness_values_for_drawing, none_indices)

                # Invert fitness values so that weaker batches (lower fitness) receive
                # higher replacement probability. eps avoids zero weights when all
                # candidates share equal fitness.
                fitness_values_for_drawing_inv = (
                    np.max(fitness_values_for_drawing)
                    - fitness_values_for_drawing
                    + np.finfo(float).eps
                )
                # Normalise to form a valid probability distribution.
                fitness_values_for_drawing_inv = fitness_values_for_drawing_inv / np.sum(
                    fitness_values_for_drawing_inv
                )

                # Sample without replacement so the same slot is not chosen twice.
                nr_indices_needed = batches_to_add - len(indices_to_update)
                indices_to_update.extend(
                    self.rng.choice(
                        indices_to_draw_from,
                        size=nr_indices_needed,
                        replace=False,
                        p=fitness_values_for_drawing_inv,
                    )
                )

        indices_to_update = np.array(indices_to_update)

        # --- Insert new batches at the selected pool slots ---
        cur_batch = iteration_state.get_batch()
        n_insertable = len(indices_to_update)

        # Snapshot the seeds about to be overwritten, for event logging
        old_batches = self.pool[indices_to_update].copy()

        # Take only as many new mutated batches as we have available slots.
        # n_insertable = len(indices_to_update), so this slices the first N batches
        # from the current iteration's mutated output.
        new_batches = cur_batch[:n_insertable]

        self.pool[indices_to_update] = new_batches

        # --- Streamlit logging: register new seeds + log replace event ---
        iteration_nr = iteration_state.current_iteration_number

        # Stamp origin_number + creation_location BEFORE registration/logging
        for i, slot_idx in enumerate(indices_to_update):
            for pos, seed in enumerate(new_batches[i]):
                if seed is not None:
                    self._assign_location_if_unset(
                        seed,
                        iteration=iteration_nr,
                        slot=int(slot_idx),
                        position=pos,
                    )

        self._register_batch(new_batches, created_iteration=iteration_nr)
        self._write_event_rows(
            iteration_nr=iteration_nr,
            event="replace",
            slot_indices=indices_to_update,
            new_batches=new_batches,
            old_batches=old_batches,
        )

        iteration_state.update_batch_pool_writeback_indices(writeback_indices=indices_to_update)

        # Recompute batch information and fitness values to reflect the newly inserted batches.
        self.update_batch_from_iteration_state(iteration_state=iteration_state)

        # Snapshot the pool *after* insertion + batch info refresh
        self._log_pool_snapshot(iteration_nr=iteration_nr)

        return np.array(indices_to_update)

    def _get_n_weakest_indices(self, n: int) -> np.ndarray:
        """Returns the indices of the batches with the lowest fitness values.

        Empty slots (NaN fitness) are treated as weakest so they are filled first.
        Over-mutation is handled separately by :class:`OverMutationTermination`
        via :meth:`all_seeds_overmutated`, so no slot is excluded here.

        Fitness values must be up to date before calling this method.

        Args:
            n (int): Number of indices to return.

        Returns:
            np.ndarray: The indices with the lowest fitness values.
                Shape: (min(n, max_size),), dtype: int.
        """
        if self.max_size <= n:
            return np.arange(self.max_size)

        # NaN → -1 so empty slots sort first (weakest).
        fitness_vals = np.nan_to_num(self.fitness_vals, copy=True, nan=-1)
        return np.argpartition(fitness_vals, n)[:n]

    def get_backup_value(self) -> tuple[FuzzingSeed, float]:
        """Returns a seed and fitness value from the backup queue.

        Selects a seed from the 20% of original resources with the fewest offspring,
        then draws uniformly at random from that subset.

        Returns:
            Tuple[FuzzingSeed, float]: A tuple containing the selected FuzzingSeed
                and the corresponding fitness value (the mean of current fitness values).
        """
        # Get the seed
        values = np.fromiter(
            (tpl[0].offspring_count for tpl in self.original_resources_and_labels), dtype=int
        )
        # Get the indices from the 20% of the lowest values
        # Calculate the number of elements to select (20% of total).
        # At least one element, otherwise pools with fewer than 5 distinct originals
        # would yield an empty candidate set and rng.choice would raise.
        num_to_select = max(1, int(len(values) * 0.2))
        lowest_indices = np.argsort(values)[:num_to_select]
        # Randomly draw from those indices
        selected_index = self.rng.choice(lowest_indices)
        # Get the corresponding value
        backup_seed = FuzzingSeed(
            history_depth=self.history_depth,
            initial_resource=self.original_resources_and_labels[selected_index][0],
            label=self.original_resources_and_labels[selected_index][1],
        )
        # Set the prob as the mean of the current fitness values
        fitness_val_to_integrate = float(np.mean(self.fitness_vals))
        return backup_seed, fitness_val_to_integrate

    def log_seedpool_state(self, iteration_nr: int) -> None:
        """Logs the current state of the seed pool to MLflow and local CSV files.

        Logs diversity metrics, probability distribution statistics, and original
        resource mutation distribution for the given iteration.

        Each CSV file shares the same layout:
            - First row (written once): ``iteration;slot_0;slot_1;...;slot_N``
            - Subsequent rows: ``<iteration_nr>;<value_0>;<value_1>;...;<value_N>``

        Args:
            iteration_nr (int): The current iteration number.
        """
        nr_div_resource_in_pool, max_nr_of_org_resource_in_pool = (
            self._get_diverse_original_resource_information_for_current_pool()
        )
        self.mlflow_logger.log_metric_to_mlflow(
            key="nr_div_resource_in_pool", value=nr_div_resource_in_pool, step=iteration_nr
        )
        self.mlflow_logger.log_metric_to_mlflow(
            key="max_nr_of_org_resource_in_pool",
            value=max_nr_of_org_resource_in_pool,
            step=iteration_nr,
        )

        # Get probability distribution information
        max_prob, min_prob, tv_dist_to_uniform = self._get_prob_dist_information_for_current_pool()
        self.mlflow_logger.log_metric_to_mlflow(
            key="max_prob_in_seedpool", value=max_prob, step=iteration_nr
        )
        self.mlflow_logger.log_metric_to_mlflow(
            key="min_prob_in_seedpool", value=min_prob, step=iteration_nr
        )
        self.mlflow_logger.log_metric_to_mlflow(
            key="tv_dist_seedpool_to_uniform", value=tv_dist_to_uniform, step=iteration_nr
        )

        # Get diverse seed information
        try:
            tv_dist, max_value, min_value = self.get_diverse_original_resource_information()
            self.mlflow_logger.log_metric_to_mlflow(
                key="max_value_org_seed_mutated", value=max_value, step=iteration_nr
            )
            self.mlflow_logger.log_metric_to_mlflow(
                key="min_value_org_seed_mutated", value=min_value, step=iteration_nr
            )
            self.mlflow_logger.log_metric_to_mlflow(
                key="tv_dist_org_seed_mutated_to_uniform", value=tv_dist, step=iteration_nr
            )
        except ValueError:
            # Raised when no offspring has been generated yet; nothing to log.
            pass

        # ---- CSV helpers ----
        seedpool_dir = os.path.join(self.mlflow_logger.output_path, "seedpool")
        n_slots = len(self.fitness_vals)
        # Column header shared by all three files
        col_headers = "iteration;" + ";".join(f"slot_{i}" for i in range(n_slots)) + "\n"

        def _fmt(v: float) -> str:
            """Formats a float value, preserving NaN as the string 'NaN'."""
            return "NaN" if np.isnan(v) else f"{v:.6f}"

        def _append_csv(filename: str, values: np.ndarray) -> None:
            """Writes a header row on first access, then appends one data row.

            Args:
                filename (str): CSV filename inside the seedpool directory.
                values (np.ndarray): 1-D array of per-slot values for this iteration.
            """
            filepath = os.path.join(seedpool_dir, filename)
            is_new = not os.path.exists(filepath) or os.path.getsize(filepath) == 0
            with open(filepath, "a", newline="") as f:
                if is_new:
                    f.write(col_headers)
                f.write(f"{iteration_nr};" + ";".join(_fmt(float(v)) for v in values) + "\n")

        # fitness_probs.csv — normalized selection probability per pool slot
        _append_csv("fitness_probs.csv", self.fitness_probabilities)

        # fitness_vals.csv — raw fitness value per pool slot (NaN = over-mutated or unfilled)
        _append_csv("fitness_vals.csv", self.fitness_vals)

        # mutation_counts.csv — max semantic mutation count among seeds in each batch;
        # unfilled (None) slots are stored as -1 to distinguish them from
        # active seeds with mutation_count == 0
        mutation_counts = np.array(
            [
                max(
                    (self._semantic_mutation_count(seed) for seed in batch if seed is not None),
                    default=-1,
                )
                for batch in self.pool
            ],
            dtype=float,
        )
        _append_csv("mutation_counts.csv", mutation_counts)

    def _get_diverse_original_resource_information_for_current_pool(self) -> tuple[int, int]:
        """Computes diversity information about original resources in the current pool.

        Returns:
            Tuple[int, int]: A tuple containing the number of distinct original
                resources currently represented in the pool and the maximum number of
                times any single original resource appears in the pool. Both are 0
                for a completely empty pool.
        """
        # Count by identity, consistent with how origin numbers are assigned.
        counts = Counter(id(seed.origin_resource) for _, _, seed in self._iter_pool_seeds())
        return len(counts), max(counts.values(), default=0)

    def _get_prob_dist_information_for_current_pool(self) -> tuple[float, float, float]:
        """Returns information about the probability distribution in the current pool.

        Returns:
            Tuple[float, float, float]: A tuple containing:

                - The maximum probability assigned to any batch in the current pool.
                - The minimum probability assigned to any batch in the current pool.
                - The total variation distance of the pool's probability distribution

                  to the uniform distribution.
        """
        max_prob = float(np.max(self.fitness_probabilities))
        min_prob = float(np.min(self.fitness_probabilities))
        target_dist = np.ones_like(self.fitness_probabilities) * (
            1 / (len(self.fitness_probabilities))
        )
        tv_dist_to_uniform = 0.5 * float(np.sum(np.abs(self.fitness_probabilities - target_dist)))
        return max_prob, min_prob, tv_dist_to_uniform

    def get_diverse_original_resource_information(self) -> tuple[float, float, float]:
        """Returns statistics about the original resource mutation distribution.

        Computes how evenly the original seeds have been mutated relative to a uniform
        distribution across all original resources up to the current point of the
        fuzzing campaign.

        Returns:
            Tuple[float, float, float]: A tuple containing:

                - The total variation distance of the mutation distribution over original

                  resources from the uniform distribution.
                - The maximum fraction of mutations attributed to a single original seed.
                - The minimum fraction of mutations attributed to a single original seed.

        Raises:
            ValueError: If no offspring has been generated yet.
        """
        # First get the tv_distance to the original seeds uniform
        values = np.fromiter(
            (tpl[0].offspring_count for tpl in self.original_resources_and_labels), dtype=int
        )
        if np.sum(values) == 0:
            raise ValueError
        values = values / np.sum(values)
        tv_dist = 0.5 * np.sum(
            np.abs(values - (np.ones_like(values) * (1 / len(self.original_resources_and_labels))))
        )
        return tv_dist, np.max(values), np.min(values)

    def _assign_location_if_unset(
        self, seed: FuzzingSeed, iteration: int, slot: int, position: int
    ) -> None:
        """Stamps a seed with its lineage number and pool location, once.

        Assigns a small deterministic ``origin_number`` (per distinct origin
        resource) and a ``creation_location`` of ``(iteration, slot, position)``
        to ``seed`` if these have not already been set. Existing values are
        left untouched, since a seed's location is fixed at insertion time.

        Args:
            seed (FuzzingSeed): The seed to stamp.
            iteration (int): The iteration at which the seed was inserted into the pool.
            slot (int): The pool slot (row index) the seed occupies.
            position (int): The position within the batch (column index).
        """
        if seed._origin_number is None:
            origin_key = id(seed.origin_resource)
            if origin_key not in self._origin_resource_to_number:
                self._origin_resource_to_number[origin_key] = len(self._origin_resource_to_number)
            seed._origin_number = self._origin_resource_to_number[origin_key]
        if seed._creation_location is None:
            seed._creation_location = (iteration, slot, position)

    # ------------------------------------------------------------------
    # Streamlit-facing logging helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _semantic_mutation_count(seed: FuzzingSeed) -> int:
        """Total mutations in the lineage excluding IdentityBackup no-ops."""
        return sum(
            v
            for k, v in seed._mutation_type_count.items()
            if not k.startswith("IdentityBackupMutation")
        )

    def _register_seed(self, seed: FuzzingSeed | None, created_iteration: int) -> None:
        """Register a seed in seeds_registry.csv (keyed on display_id)."""
        if seed is None:
            return
        did = seed.display_id
        if did is None or did in self._registered_display_ids:
            return
        self._registered_display_ids.add(did)

        mutation_name = (
            str(seed.last_applied_mutation) if seed.last_applied_mutation is not None else ""
        )
        parent_did = seed.parent_display_id or ""
        origin_number = "" if seed.origin_number is None else seed.origin_number

        is_new = (
            not os.path.exists(self._registry_path) or os.path.getsize(self._registry_path) == 0
        )
        with open(self._registry_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter=";", quoting=csv.QUOTE_MINIMAL)
            if is_new:
                writer.writerow(
                    [
                        "display_id",
                        "parent_display_id",
                        "origin_number",
                        "label",
                        "created_iteration",
                        "mutation_name",
                        "mutation_count",
                    ]
                )
            writer.writerow(
                [
                    did,
                    parent_did,
                    origin_number,
                    seed.label or "",
                    created_iteration,
                    mutation_name,
                    self._semantic_mutation_count(seed),
                ]
            )

    @staticmethod
    def _ids_of(batch_row) -> str:
        """Comma-separated display_ids for one slot (or '' if empty)."""
        if batch_row is None:
            return ""
        return ",".join(
            s.display_id for s in batch_row if s is not None and s.display_id is not None
        )

    def _register_pool_seeds(self, created_iteration: int) -> None:
        """Register every non-None seed currently present in the pool."""
        for _, _, seed in self._iter_pool_seeds():
            self._register_seed(seed, created_iteration=created_iteration)

    def _register_batch(self, batch: np.ndarray, created_iteration: int) -> None:
        """Register every seed in a 2D batch (shape: n_batches × batch_size)."""
        for sub_batch in batch:
            for seed in sub_batch:
                self._register_seed(seed, created_iteration=created_iteration)

    def _log_pool_snapshot(self, iteration_nr: int) -> None:
        """Append one row per slot describing pool state at this iteration."""
        is_new = (
            not os.path.exists(self._snapshots_path) or os.path.getsize(self._snapshots_path) == 0
        )
        with open(self._snapshots_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter=";", quoting=csv.QUOTE_MINIMAL)
            if is_new:
                writer.writerow(["iteration", "slot", "seed_ids"])
            for slot_idx, batch in enumerate(self.pool):
                writer.writerow([iteration_nr, slot_idx, self._ids_of(batch)])

    def _write_event_rows(
        self,
        iteration_nr: int,
        event: str,
        slot_indices: np.ndarray,
        new_batches: np.ndarray,
        old_batches: np.ndarray | None,
    ) -> None:
        """Append (iteration, event, slot, seed_ids, prev_seed_ids) rows."""
        is_new = not os.path.exists(self._events_path) or os.path.getsize(self._events_path) == 0
        with open(self._events_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter=";", quoting=csv.QUOTE_MINIMAL)
            if is_new:
                writer.writerow(
                    [
                        "iteration",
                        "event",
                        "slot",
                        "seed_ids",
                        "prev_seed_ids",
                    ]
                )
            for i, slot in enumerate(slot_indices):
                new_ids = self._ids_of(new_batches[i])
                old_ids = self._ids_of(old_batches[i]) if old_batches is not None else ""
                writer.writerow([iteration_nr, event, int(slot), new_ids, old_ids])

    def log_selection_event(
        self,
        iteration_nr: int,
        selected_slot_indices: np.ndarray,
        parent_batch: np.ndarray,
    ) -> None:
        """Logs which pool slots contributed parent seeds to this iteration's mutation.

        Call from the fuzzing loop *before* mutation — ``parent_batch`` should be
        the pre-mutation batch returned by the seed selection strategy.
        """
        # Parent seeds are already in the pool and therefore already registered,
        # but we call _register_seed defensively in case the call order changes.
        self._register_batch(parent_batch, created_iteration=iteration_nr)
        self._write_event_rows(
            iteration_nr=iteration_nr,
            event="select",
            slot_indices=selected_slot_indices,
            new_batches=parent_batch,
            old_batches=None,
        )
