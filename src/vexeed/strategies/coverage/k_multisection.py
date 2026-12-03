"""k-multisection and neuron boundary coverage metrics."""

from __future__ import annotations

import math
import os
from copy import deepcopy
from typing import Literal, cast

import numpy as np
import torch
from pydantic import Field
from tqdm import tqdm

from vexeed.interfaces.coverage import BaseCoverageSpec, NNCoverage
from vexeed.registry import coverage
from vexeed.store.base import DataQuerySpec
from vexeed.utils.cache_manager import CacheManager
from vexeed.utils.helper import get_spec_hash
from vexeed.utils.strict_model import StrictSpec


class CoverageInitializationDataSpec(StrictSpec):
    """Specification for the data used to initialise coverage bounds."""

    data: DataQuerySpec = Field(description="Reference to initialization data.")
    fraction_used: float = Field(
        default=1.0, description="Fraction of init data to use.", ge=0.0, le=1.0
    )
    batch_size: int = Field(default=32, description="Batch size for bound initialization.", gt=0)


@coverage.register("k_multisection")
class KMultisectionCoverage(
    NNCoverage[
        Literal[
            "new",
            "total",
            "batch",
            "neuronBoundaryTotal",
            "neuronBoundaryBatch",
            "neuronBoundaryNew",
            "gain",
        ]
    ]
):
    """Computes the kMultisection and boundary Coverage."""

    class Spec(BaseCoverageSpec):
        """Specification for the k-multisection coverage."""

        style: Literal["k_multisection"]
        coverage_type: Literal[
            "new",
            "total",
            "batch",
            "neuronBoundaryTotal",
            "neuronBoundaryBatch",
            "neuronBoundaryNew",
            "gain",
        ]
        initialization_data: CoverageInitializationDataSpec = Field(
            description="Data used to initialize bounds for the coverage metric."
        )
        k: int = Field(gt=0, description="Number of sections (bins).")
        alias: str | None = None

    def __init__(
        self,
        spec: KMultisectionCoverage.Spec,
        model,
        data_store,
        pool_batch_size: int,
        random_seed: int,
        **kwargs,
    ) -> None:
        """Initialises the KMultisectionCoverage.

        Args:
            spec (KMultisectionCoverage.Spec): Coverage specification.
            model (Any): The model under test.
            data_store (DataStore): Store providing the bound initialisation data.
            pool_batch_size (int): Number of seeds per pool batch.
            random_seed (int): Seed for sampling the initialisation data.
            **kwargs: Ignored.
        """
        super().__init__(spec, model, pool_batch_size)
        self.k = spec.k
        self._random_seed = random_seed

        self.frac_of_init_data = spec.initialization_data.fraction_used
        self.batch_size_for_bound_init = spec.initialization_data.batch_size

        self._init_data_spec = spec.initialization_data
        self._data_store = data_store

        self.total_act = []

        relevant_spec: dict = deepcopy(spec.model_dump())
        del relevant_spec["style"]
        relevant_spec["model"] = self.model._metadata.hash
        self.rel_spec_hash = get_spec_hash(relevant_spec)

    def __str__(self) -> str:
        return f"kMultisectionCoverage_{self.k}"

    def _compute_buckets_vectorized(self, layer: np.ndarray, layer_index: int) -> np.ndarray:
        """One-hot encodes each activation into its ``k + 2`` buckets (incl. boundaries)."""
        lower = self.min_bounds[layer_index]
        upper = self.max_bounds[layer_index]
        k = self.k

        buckets = np.zeros(layer.shape + (k + 2,), dtype=bool)

        range_size = upper - lower
        valid_range = range_size > 0
        safe_range = np.where(valid_range, range_size, 1.0)

        normalized = (layer - lower) / (safe_range / k)
        raw_indices = np.floor(normalized).astype(int) + 1

        raw_indices = np.where(layer < lower, 0, raw_indices)
        raw_indices = np.where(layer > upper, k + 1, raw_indices)
        raw_indices = np.where(layer == upper, k, raw_indices)
        raw_indices = np.clip(raw_indices, 0, k + 1)

        indices = list(np.indices(layer.shape))
        indices.append(raw_indices)
        buckets[tuple(indices)] = True

        degenerate_mask = ~valid_range
        bucket_mask = np.zeros(k + 2, dtype=bool)
        bucket_mask[1:-1] = True
        expanded_degenerate = degenerate_mask[np.newaxis, ..., np.newaxis]
        combined_mask = expanded_degenerate & bucket_mask
        buckets = buckets | combined_mask

        return buckets

    def update_activations(
        self,
        inp: list[torch.Tensor] | list[np.ndarray],
        iteration_nr: int,
        model_prediction_parameters: dict,
        **kwargs,
    ) -> None:
        """Buckets the new activations and merges the previous ones into the total coverage.

        Bounds are computed lazily from the initialisation data on the first call.

        Args:
            inp (list[torch.Tensor] | list[np.ndarray]): Activations per layer.
            iteration_nr (int): The current iteration number.
            model_prediction_parameters (dict): Prediction parameters for bound initialisation.
            **kwargs: Ignored.
        """
        if torch.is_tensor(inp[0]):
            inp = cast(list[torch.Tensor], inp)
            inp = NNCoverage._torch_to_numpy(inp)

        inp = cast(list[np.ndarray], inp)

        if self.inp_act is not None:
            for layer_index, layer in enumerate(self.inp_act):
                reduced = np.any(layer, axis=0)
                self.total_act[layer_index] = np.logical_or(self.total_act[layer_index], reduced)
        else:
            dims = [layer.shape[1:] for layer in inp]
            (
                self.max_bounds,
                self.min_bounds,
            ) = KMultisectionCoverage._compute_upper_and_lower_bounds(
                dims=dims,
                model=self.model,
                frac_of_training_data=self.frac_of_init_data,
                batch_size_for_bound_init=self.batch_size_for_bound_init,
                init_data_spec=self._init_data_spec,
                data_store=self._data_store,
                model_prediction_parameters=model_prediction_parameters or {},
                random_seed=self._random_seed,
            )
            self.total_act = []
            for dim in dims:
                self.total_act.append(np.zeros(dim + (self.k + 2,), dtype=bool))

        self.inp_act = []
        for layer_index, layer in enumerate(inp):
            buckets = self._compute_buckets_vectorized(layer, layer_index)
            self.inp_act.append(buckets)
        self.last_updated = iteration_nr

    def _get_total_coverage(self, r_boundary_cov: bool = False) -> float:
        """Fraction of buckets covered so far, including the current activations."""
        if r_boundary_cov:
            sli = np.s_[..., [0, -1]]
        else:
            sli = np.s_[..., 1:-1]

        sum_buckets = 0
        total_size = 0
        for layer_index, layer in enumerate(self.inp_act):
            reduced = np.any(layer, axis=0)
            sum_buckets += np.logical_or(self.total_act[layer_index][sli], reduced[sli]).sum()
            total_size += layer[sli].size / layer.shape[0]
        return sum_buckets / total_size

    def _get_new_coverage(self, r_boundary_cov: bool = False) -> np.ndarray:
        """Per-batch fraction of buckets newly covered relative to the total coverage."""
        if r_boundary_cov:
            sli = np.s_[..., [0, -1]]
        else:
            sli = np.s_[..., 1:-1]

        number_of_seeds = self.inp_act[0].shape[0]
        number_of_batches = int(number_of_seeds / self.pool_batch_sz)
        coverages = np.zeros(number_of_batches)

        for batch_ind in range(number_of_batches):
            sum_new_buckets_covered = 0
            total_size = 0
            for inp_layer, total_layer in zip(self.inp_act, self.total_act):
                new_total_covered = np.logical_or(
                    total_layer[sli],
                    np.any(
                        inp_layer[
                            batch_ind * self.pool_batch_sz : (batch_ind * self.pool_batch_sz)
                            + self.pool_batch_sz
                        ][sli],
                        axis=0,
                    ),
                ).sum()
                sum_new_buckets_covered += new_total_covered - total_layer[sli].sum()
                total_size += total_layer[sli].size
            coverages[batch_ind] = sum_new_buckets_covered / total_size
        return coverages

    def _get_batch_coverage(self, r_boundary_cov: bool = False) -> np.ndarray:
        """Per-batch fraction of buckets covered by that batch alone."""
        if r_boundary_cov:
            sli = np.s_[..., [0, -1]]
        else:
            sli = np.s_[..., 1:-1]

        number_of_seeds = self.inp_act[0].shape[0]
        number_of_batches = int(number_of_seeds / self.pool_batch_sz)
        coverages = np.zeros(number_of_batches)

        for batch_ind in range(number_of_batches):
            sum_buckets = 0
            total_size = 0
            for layer in self.inp_act:
                reduced = np.any(
                    layer[
                        batch_ind * self.pool_batch_sz : (batch_ind * self.pool_batch_sz)
                        + self.pool_batch_sz
                    ][sli],
                    axis=0,
                )
                sum_buckets += reduced.sum()
                total_size += (
                    layer[
                        batch_ind * self.pool_batch_sz : (batch_ind * self.pool_batch_sz)
                        + self.pool_batch_sz
                    ][sli].size
                    / self.pool_batch_sz
                )
            coverages[batch_ind] = sum_buckets / total_size
        return coverages

    def get_coverage(self, cur_iteration_nr: int, cov_type: str) -> float | np.ndarray:
        """Returns the requested coverage for the current iteration.

        Args:
            cur_iteration_nr (int): The current iteration number.
            cov_type (str): One of ``total``, ``new``, ``batch`` or their
                ``neuronBoundary*`` counterparts.

        Returns:
            float | np.ndarray: Total coverage (float) or per-batch coverage (array).
        """
        assert cur_iteration_nr == self.last_updated
        if cov_type == "total":
            return self._get_total_coverage()
        elif cov_type == "new":
            return self._get_new_coverage()
        elif cov_type == "batch":
            return self._get_batch_coverage()
        elif cov_type == "neuronBoundaryTotal":
            return self._get_total_coverage(r_boundary_cov=True)
        elif cov_type == "neuronBoundaryNew":
            return self._get_new_coverage(r_boundary_cov=True)
        elif cov_type == "neuronBoundaryBatch":
            return self._get_batch_coverage(r_boundary_cov=True)
        else:
            raise ValueError(f"Coverage type {cov_type} not implemented for this class.")

    @staticmethod
    def _compute_upper_and_lower_bounds(
        dims: list[tuple[int, ...]],
        model,
        frac_of_training_data: float,
        batch_size_for_bound_init: int,
        init_data_spec: CoverageInitializationDataSpec,
        data_store,
        model_prediction_parameters: dict,
        random_seed,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Computes (or loads from cache) per-neuron ``(max, min)`` bounds on the init data."""
        from vexeed.store.sql.duckdb import sql_to_df

        cache = CacheManager(root_dir=os.path.join("cache", "coverageBounds"), default_quota=8)
        data_hash = data_store.get_data_fingerprint(init_data_spec.data.value)

        meta = {
            "model_uuid": model._metadata.uuid,
            "batch_size_for_bound_init": int(batch_size_for_bound_init),
            "data_hash": data_hash,
        }
        key = cache.make_key(namespace="kmultisection_bounds", meta=meta)

        loaded = cache.load(key, meta)
        if isinstance(loaded, dict) and "upper_0" in loaded and "lower_0" in loaded:
            max_bounds = [loaded[f"upper_{i}"] for i in range(len(dims))]
            min_bounds = [loaded[f"lower_{i}"] for i in range(len(dims))]
            return max_bounds, min_bounds

        init_data = sql_to_df(data_store.resolve_tables(init_data_spec.data.value)[0])
        assert init_data.shape[1] == 1, f"Expected 1 column got {init_data.shape[1]}"
        init_data = init_data.iloc[:, 0]

        min_bounds = []
        max_bounds = []
        for dim in dims:
            min_bounds.append(np.full(dim, float("inf"), dtype=float))
            max_bounds.append(np.full(dim, float("-inf"), dtype=float))

        if frac_of_training_data != 1:
            init_data = init_data.sample(frac=frac_of_training_data, random_state=random_seed)

        if (len(init_data) % batch_size_for_bound_init) != 0:
            init_data = init_data[
                0 : ((len(init_data) // batch_size_for_bound_init) * batch_size_for_bound_init)
            ]
        init_data = init_data.tolist()

        for i in tqdm(
            range(0, len(init_data), batch_size_for_bound_init),
            colour="green",
            desc="Initializing coverage bounds",
        ):
            data_input = [{"value": text} for text in init_data[i : i + batch_size_for_bound_init]]

            result = model.predict(
                data_input,
                {
                    "return_activations": True,
                    "return_logits": False,
                    **model_prediction_parameters,
                },
            )
            activations = result["activations"]
            assert isinstance(activations, list)
            if torch.is_tensor(activations[0]):
                activations = cast(list[torch.Tensor], activations)
                activations = NNCoverage._torch_to_numpy(activations)
            for index, layer in enumerate(activations):
                max_bounds[index] = np.maximum(max_bounds[index], np.max(layer, axis=0))
                min_bounds[index] = np.minimum(min_bounds[index], np.min(layer, axis=0))

        arrays: dict[str, np.ndarray] = {}
        for i in range(len(dims)):
            arrays[f"upper_{i}"] = max_bounds[i]
            arrays[f"lower_{i}"] = min_bounds[i]
        cache.save(key, arrays, meta)

        return max_bounds, min_bounds

    @staticmethod
    def _get_bucket_index(val: float, upper_bound: float, lower_bound: float, k: int) -> np.ndarray:
        """Returns a one-hot ``k + 2`` vector marking the bucket of a single value."""
        if val < lower_bound:
            res = np.zeros(k + 2, dtype=bool)
            res[0] = True
            return res
        elif val > upper_bound:
            res = np.zeros(k + 2, dtype=bool)
            res[k + 1] = True
            return res
        elif val == upper_bound:
            res = np.zeros(k + 2, dtype=bool)
            res[k] = True
            return res
        else:
            bucket_ind = (
                int(math.floor((val - lower_bound) // ((upper_bound - lower_bound) / k))) + 1
            )
            res = np.zeros(k + 2, dtype=bool)
            res[bucket_ind] = True
            return res
