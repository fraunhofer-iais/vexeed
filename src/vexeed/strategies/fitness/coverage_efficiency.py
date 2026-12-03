"""Coverage-efficiency fitness function with origin diversity."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field, model_validator
from sklearn.preprocessing import MinMaxScaler

from vexeed.interfaces.fitness import FitnessFunction
from vexeed.registry import fitness
from vexeed.utils.custom_exceptions import ConfigurationError
from vexeed.utils.strict_model import StrictSpec

if TYPE_CHECKING:
    from vexeed.core.pool import SeedPool


@fitness.register("coverage_efficiency")
class FitnessFunctionCoverageEfficiency(FitnessFunction):
    """Fitness based on average coverage efficiency plus seed-level origin diversity.

    The fitness value for batch *i* is:

        F_i = (1 - λ) avg_cov_i + λ · D_i

    where:
    - avg_cov_i = (1/n_i) · Σ_{t=1}^{n_i} cov_scaled_i(t)
                  (mean of MinMax-scaled coverage values across all selections of batch i)
    - n_i = number of times batch i has been selected and evaluated
    - D_i = (1/|B_i|) Σ_{s∈B_i} log(1 + S/c_s) / log(1 + S)
    - λ = diversity_weight hyperparameter

    Both components are bounded in [0, 1], so λ directly controls the
    percentage contribution of diversity relative to average coverage.

    The coverage component rewards batches that consistently produce
    high coverage. Using the average (rather than cumulative sum) ensures
    the component remains bounded and does not grow unboundedly with the
    number of selections.

    The diversity component rewards batches whose seeds originate from rare
    original resources in the pool, encouraging exploration of under-represented
    inputs.

    Batch information layout (4 columns):
        Col 0: Cumulative scaled coverage (running sum, divided by Col 3 at fitness time)
        Col 1: (Reserved, unused)
        Col 2: Seed-level IDF diversity score (updated globally)
        Col 3: Number of times batch has been selected (n_i)
    """

    class Spec(StrictSpec):
        """Specification for the coverage-efficiency fitness function."""

        style: Literal["coverage_efficiency"] = Field(
            description="Discriminator that selects the coverage-efficiency fitness function."
        )
        nr_last_batch_for_scaling: int = Field(
            description="Rolling window size used to fit the MinMaxScaler on recent coverage values.",
            ge=1,
        )
        diversity_weight: float = Field(
            description="Weight λ controlling the diversity component's contribution (0–1).",
            ge=0.0,
            le=1.0,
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
        """Initialises the FitnessFunctionCoverageEfficiency.

        Args:
            spec (Spec): Specification containing:
                - nr_last_batch_for_scaling (int): Rolling window size for MinMaxScaler.
                - diversity_weight (float): Weight λ for the diversity component.
                - new_batches_ff_strategy (str): 'mean' or 'inherit'.
                - inheritance_weight (Optional[float]): Multiplier when strategy is 'inherit'.
        """
        self.nr_of_information: int = 4

        # Coverage scaling (rolling window MinMaxScaler).
        # The scaler is fitted on the last W raw coverage values to normalize
        # incoming coverage to [0, 1] relative to recently observed values.
        self.last_cov_values = np.full(
            shape=spec.nr_last_batch_for_scaling, fill_value=np.nan, dtype=float
        )
        self._cov_scaler = MinMaxScaler(clip=True)

        # Diversity weight λ — controls how much the IDF-based diversity score
        # contributes relative to the coverage component.
        self._diversity_weight = spec.diversity_weight

        # New-batch initialization strategy
        self._new_batches_ff_strategy = spec.new_batches_ff_strategy
        self._inheritance_weight = spec.inheritance_weight

    # ------------------------------------------------------------------
    # Core fitness calculation
    # ------------------------------------------------------------------

    def calculate_fitness_function_val(
        self,
        batch_information: np.ndarray,
    ) -> np.ndarray:
        """Computes fitness as average-coverage + λ · diversity.

        The formula is:

            F_i = (1 - λ) (cumcov_i / n_i) + λ · D_i

        where cumcov_i / n_i yields the average scaled coverage per selection,
        bounded in [0, 1]. The diversity term D_i is also in (0, 1],
        so the total fitness is bounded by 1 + λ.

        Args:
            batch_information (np.ndarray): Per-batch tracked information.
                Shape: (poolsize, 4), dtype: float.
                Col 0: cumulative scaled coverage (running sum)
                Col 1: (reserved, unused)
                Col 2: IDF diversity score
                Col 3: number of times selected (n_i)

        Returns:
            np.ndarray: The computed fitness values for each batch. NaN is assigned
                where information is not yet available.
                Shape: (poolsize,), dtype: float.
        """
        cumcov = batch_information[:, 0]
        diversity = batch_information[:, 2]
        n_selections = batch_information[:, 3]

        # Average coverage: cumcov / n_i → bounded in [0, 1] since each
        # individual scaled coverage value is in [0, 1].
        safe_n = np.where(np.isnan(n_selections), np.nan, np.maximum(n_selections, 1.0))
        avg_cov = cumcov / safe_n

        # Diversity contribution: λ · D_i (treat NaN diversity as 0 so it does
        # not pollute the fitness when diversity info is unavailable)
        div_contribution = self._diversity_weight * np.nan_to_num(diversity, nan=0.0)

        fitness = (1 - self._diversity_weight) * avg_cov + div_contribution

        # Floor non-NaN values by eps to prevent absorbing zeros in the
        # probability distribution (NaN is preserved for backup replacement).
        return np.where(np.isnan(fitness), fitness, np.maximum(fitness, 1e-6))

    # ------------------------------------------------------------------
    # Main loop update (before pool backwrite)
    # ------------------------------------------------------------------

    def get_new_batch_information_main_loop(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Updates batch info with new coverage, selection count, and diversity.

        Called during the main loop after the model has been queried. Updates:
        - Col 0: adds the new scaled coverage to the running sum for selected batches.
        - Col 2: recomputes IDF diversity globally (pool composition may have changed).
        - Col 3: increments the selection counter for selected batches.

        Args:
            old_batch_info (np.ndarray): The old batch information.
                Shape: (poolsize, 4), dtype: float.
            iteration_state (CurrentInformation): Current iteration state holding
                the selected batch, its pool indices, and coverage values.

        Returns:
            np.ndarray: Updated batch information.
                Shape: (poolsize, 4), dtype: float.

        Raises:
            ConfigurationError: If the 'ffCoverage' alias cannot be found in
                iteration_state.
        """
        # --- 1. Get and scale coverage ---
        try:
            new_coverages = iteration_state.get_coverage(alias="ffCoverage")
        except Exception:
            raise ConfigurationError(
                "The fitness function cannot find the alias 'ffCoverage'. "
                "Make sure to define the alias ffCoverage for the coverage "
                "that you want to use with this fitness function."
            )

        # Update the rolling window scaler with new raw values
        self._track_cov_value(new_coverages)
        # Scale to [0, 1] using the current window's min/max
        scaled_cov = self._cov_scaler.transform(new_coverages.reshape(-1, 1)).reshape(-1)

        indices = iteration_state.get_batch_pool_indices()

        # --- 2. Update cumulative coverage (Col 0) ---
        # Add scaled coverage to the running sum; NaN → 0 for first-time accumulation
        old_cumcov = old_batch_info[indices, 0]
        old_cumcov = np.where(np.isnan(old_cumcov), 0.0, old_cumcov)
        old_batch_info[indices, 0] = old_cumcov + scaled_cov

        # --- 3. Increment selection count (Col 3) ---
        # n_i tracks how many times this batch has been evaluated, used as
        # the denominator when computing average coverage at fitness time.
        old_n = old_batch_info[indices, 3]
        old_n = np.where(np.isnan(old_n), 0.0, old_n)
        old_batch_info[indices, 3] = old_n + 1.0

        # --- 4. Update diversity scores globally (Col 2) ---
        # Diversity depends on the full pool composition, so recompute for all slots.
        self._update_diversity_scores(old_batch_info, iteration_state.pool)

        return old_batch_info

    # ------------------------------------------------------------------
    # Pre-loop initialization
    # ------------------------------------------------------------------

    def get_initial_batch_information_pre_loop(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Initialises the coverage scaler from pre-loop activations; leaves info as NaN.

        During the pre-loop, no coverage efficiency can be computed yet because
        batches have not been mutated. However, the raw coverage values are used
        to seed the MinMaxScaler so it has a meaningful range when the main loop
        begins.

        Args:
            old_batch_info (np.ndarray): Batch information, initially all NaN.
                Shape: (poolsize, 4), dtype: float.
            iteration_state (CurrentInformation): Pre-loop iteration state.

        Returns:
            np.ndarray: Unchanged (all NaN).
                Shape: (poolsize, 4), dtype: float.

        Raises:
            ConfigurationError: If the 'ffCoverage' alias cannot be found.
        """
        try:
            new_coverages = iteration_state.get_coverage(alias="ffCoverage")
        except Exception:
            raise ConfigurationError(
                "The fitness function cannot find the alias 'ffCoverage'. "
                "Make sure to define the alias ffCoverage for the coverage "
                "that you want to use with this fitness function."
            )
        # Only use the values to initialise the scaler window; do not update batch info.
        self._track_cov_value(new_coverages)
        return old_batch_info

    def get_fitness_backups_pre_loop(
        self,
        old_batch_info: np.ndarray,
        backups: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Sets backup fitness to 1.0 so every batch is likely selected at least once.

        Setting all initial backups to 1 (the theoretical maximum of the coverage
        component) ensures uniform selection probability during the first main-loop
        iterations before real fitness values become available.

        Args:
            old_batch_info (np.ndarray): The batch information.
                Shape: (poolsize, 4), dtype: float.
            backups (np.ndarray): The current backup fitness values.
                Shape: (poolsize,), dtype: float.
            iteration_state (CurrentInformation): Pre-loop state.

        Returns:
            np.ndarray: Updated backups with 1.0 at the current batch indices.
                Shape: (poolsize,), dtype: float.
        """
        seedpool_indices = iteration_state.get_batch_pool_indices()
        backups[seedpool_indices] = 1.0
        return backups

    # ------------------------------------------------------------------
    # Post-backwrite initialization for new mutated batches
    # ------------------------------------------------------------------

    def get_initial_batch_info_for_new_mutated_batches(
        self,
        old_batch_info: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Resets batch info to NaN for newly inserted batches, then refreshes diversity.

        When a new mutated batch is written back to the pool, it has no coverage
        history yet. All four columns are reset to NaN so that the backup fitness
        is used until the batch is selected and evaluated for the first time.

        Diversity scores are recomputed globally because the pool composition has
        changed (new seeds replaced old ones).

        Args:
            old_batch_info (np.ndarray): The batch information.
                Shape: (poolsize, 4), dtype: float.
            iteration_state (CurrentInformation): Post-backwrite state containing
                the indices where new batches were inserted.

        Returns:
            np.ndarray: Updated batch information with NaN at backwrite indices
                and refreshed diversity scores for all slots.
                Shape: (poolsize, 4), dtype: float.
        """
        backwrite_indices = iteration_state.get_batch_pool_writeback_indices()
        old_batch_info[backwrite_indices] = np.full(
            shape=(len(backwrite_indices), self.nr_of_information), fill_value=np.nan
        )
        # Refresh diversity for all batches since pool composition changed
        self._update_diversity_scores(old_batch_info, iteration_state.pool)
        return old_batch_info

    def get_fitness_backups_for_new_mutated_batches(
        self,
        old_batch_info: np.ndarray,
        fitness_values: np.ndarray,
        old_backups: np.ndarray,
        iteration_state,
    ) -> np.ndarray:
        """Sets backup fitness for newly inserted batches using the configured strategy.

        Since newly inserted batches have no coverage history (all info is NaN),
        the fitness function cannot compute a real value. A backup value is assigned
        instead:

        - ``mean``: the mean of all current non-NaN fitness values, ensuring the
          new batch is neither advantaged nor disadvantaged.
        - ``inherit``: the parent batch's fitness multiplied by ``inheritance_weight``,
          giving offspring of high-fitness parents a head start.

        Args:
            old_batch_info (np.ndarray): The batch information.
                Shape: (poolsize, 4), dtype: float.
            fitness_values (np.ndarray): The current fitness values for all batches.
                Shape: (poolsize,), dtype: float.
            old_backups (np.ndarray): The current backup fitness values.
                Shape: (poolsize,), dtype: float.
            iteration_state (CurrentInformation): Post-backwrite state.

        Returns:
            np.ndarray: Updated backup values.
                Shape: (poolsize,), dtype: float.

        Raises:
            NotImplementedError: If the configured strategy is unknown.
        """
        backwrite_indices = iteration_state.get_batch_pool_writeback_indices()

        if self._new_batches_ff_strategy == "mean":
            mean_ff = np.nanmean(fitness_values)
            # Fall back to 1.0 if all values are NaN (e.g. very early in the campaign)
            old_backups[backwrite_indices] = mean_ff if not np.isnan(mean_ff) else 1.0
            return old_backups

        elif self._new_batches_ff_strategy == "inherit":
            cur_indices = iteration_state.get_batch_pool_indices()
            parent_fitness = fitness_values[cur_indices]
            assert self._inheritance_weight is not None
            # Truncate parent fitness to match the number of slots actually written back.
            # Floor by eps so a zero-fitness parent cannot propagate an absorbing zero backup.
            inherited = parent_fitness[: len(backwrite_indices)] * self._inheritance_weight
            old_backups[backwrite_indices] = np.maximum(inherited, np.finfo(float).eps)
            return old_backups

        else:
            raise NotImplementedError(
                f"new_batches_ff_strategy '{self._new_batches_ff_strategy}' is not implemented."
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _track_cov_value(self, cov_values: np.ndarray) -> None:
        """Updates the rolling window of raw coverage values and refits the MinMaxScaler.

        The scaler is fitted on the last W raw (unscaled) coverage values so that
        the scaling range adapts to recent coverage dynamics. This prevents stale
        bounds from compressing all values into a narrow band.

        Args:
            cov_values (np.ndarray): Raw coverage values from the current evaluation.
                Shape: (n_batches,), dtype: float.
        """
        # Shift existing values and insert new ones at the front
        self.last_cov_values = np.roll(self.last_cov_values, cov_values.shape[0])
        self.last_cov_values[0 : cov_values.shape[0]] = cov_values
        # Refit scaler on the updated window (NaN values are handled by MinMaxScaler)
        self._cov_scaler.fit(self.last_cov_values.reshape(-1, 1))

    def _update_diversity_scores(self, batch_info: np.ndarray, pool: SeedPool) -> None:
        """Recomputes IDF-based diversity for every batch in the pool.

        The per-batch diversity score is:

            D_i = (1/|B_i|) · Σ_{s∈B_i} log(1 + S/c_s) / log(1 + S)

        where:
        - S = total number of non-None seeds in the entire pool
        - c_s = number of seeds in the pool sharing the same origin_resource as seed s
        - B_i = set of non-None seeds in batch i

        Seeds from rare original resources receive higher individual scores (up to 1.0),
        and the batch score is the average across its seeds. This rewards both
        intra-batch heterogeneity and global rarity of origin resources.

        Args:
            batch_info (np.ndarray): Batch information array. Column 2 is updated
                in-place with the new diversity scores.
                Shape: (poolsize, 4), dtype: float.
            pool (SeedPool): The seed pool to iterate over.
        """
        # Count occurrences of each origin_resource across ALL seeds in the pool
        origin_counts: Counter = Counter()
        for batch in pool.pool:
            if batch[0] is None:
                continue
            for seed in batch:
                if seed is not None:
                    origin_counts[id(seed.origin_resource)] += 1

        S = sum(origin_counts.values())  # total non-None seeds
        if S == 0:
            # Pool is empty; diversity is undefined
            batch_info[:, 2] = np.nan
            return

        log_denom = np.log(1.0 + S)

        for idx, batch in enumerate(pool.pool):
            if batch[0] is None:
                batch_info[idx, 2] = np.nan
                continue

            seed_scores = []
            for seed in batch:
                if seed is not None:
                    c_s = origin_counts[id(seed.origin_resource)]
                    # Per-seed IDF score: log(1 + S/c_s) / log(1 + S)
                    # Ranges from log(2)/log(1+S) ≈ 0 (monopoly) to 1 (unique)
                    seed_scores.append(np.log(1.0 + S / c_s) / log_denom)

            if seed_scores:
                batch_info[idx, 2] = np.mean(seed_scores)
            else:
                batch_info[idx, 2] = np.nan
