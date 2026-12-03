"""Jensen-Shannon divergence-based coverage metric."""

from __future__ import annotations

import math
from typing import Literal, cast

import numpy as np
import torch
from pydantic import Field
from scipy.spatial.distance import jensenshannon

from vexeed.interfaces.coverage import BaseCoverageSpec, NNCoverage
from vexeed.registry import coverage
from vexeed.strategies.coverage.k_multisection import (
    CoverageInitializationDataSpec,
    KMultisectionCoverage,
)
from vexeed.utils.custom_exceptions import ConfigurationError


@coverage.register("jensen_shannon")
class JensenShannonCoverage(
    NNCoverage[Literal["total", "batch", "totalWithBoundary", "batchWithBoundary"]]
):
    """Computes a coverage measure based on the Jensen-Shannon divergence."""

    class Spec(BaseCoverageSpec):
        """Specification for the Jensen-Shannon coverage."""

        style: Literal["jensen_shannon"]
        coverage_type: Literal["total", "batch", "totalWithBoundary", "batchWithBoundary"]
        initialization_data: CoverageInitializationDataSpec = Field(
            description="Data used to initialize bounds for the coverage metric."
        )
        k: int = Field(gt=0, description="Number of bins for distribution estimate.")
        comparison_distribution: Literal["uniform"] = Field(
            description="Reference distribution for Jensen-Shannon comparison."
        )
        alias: str | None = None

    def __init__(
        self,
        spec: JensenShannonCoverage.Spec,
        model,
        data_store,
        pool_batch_size: int,
        random_seed: int,
        **kwargs,
    ) -> None:
        """Initialises the JensenShannonCoverage.

        Args:
            spec (JensenShannonCoverage.Spec): Coverage specification.
            model (Any): The model under test.
            data_store (DataStore): Store providing the bound initialisation data.
            pool_batch_size (int): Number of seeds per pool batch.
            random_seed (int): Seed for sampling the initialisation data.
            **kwargs: Ignored.
        """
        super().__init__(spec, model, pool_batch_size)
        self.comparison_distribution = spec.comparison_distribution
        self.k = spec.k
        self.frac_of_init_data = spec.initialization_data.fraction_used
        self.batch_size_for_bound_init = spec.initialization_data.batch_size
        self._random_seed = random_seed

        self._init_data_spec = spec.initialization_data
        self._data_store = data_store

        self.total_act_dist = []

    def __str__(self) -> str:
        return f"JensenShannonCoverage_{self.k}_{self.comparison_distribution}"

    def update_activations(
        self,
        inp: list[torch.Tensor] | list[np.ndarray],
        iteration_nr: int,
        model_prediction_parameters: dict = None,
        **kwargs,
    ) -> None:
        """Buckets the new activations and adds the previous ones to the total distribution.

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

        if self.inp_act is not None:
            for layer_index, layer in enumerate(self.inp_act):
                sum_inp = np.sum(layer, axis=0)
                self.total_act_dist[layer_index] = np.add(self.total_act_dist[layer_index], sum_inp)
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
            self.total_act_dist = []
            self.comparison_dist = []
            for dim in dims:
                self.total_act_dist.append(np.zeros(dim + (self.k + 2,), dtype=int))
                if self.comparison_distribution == "uniform":
                    self.comparison_dist.append(np.ones(dim + (self.k + 2,), dtype=int))
                else:
                    raise ConfigurationError(
                        f"{self.__class__.__name__}.update_activations - "
                        f"Comparison distribution not implemented."
                    )

        self.inp_act = []
        for layer_index, layer in enumerate(inp):
            buckets = np.zeros(layer.shape + (self.k + 2,), dtype=bool)
            for val_index in np.ndindex(layer.shape):
                buckets[val_index] = KMultisectionCoverage._get_bucket_index(
                    layer[val_index].item(),
                    self.max_bounds[layer_index][val_index[1:]],
                    self.min_bounds[layer_index][val_index[1:]],
                    self.k,
                )
            self.inp_act.append(buckets)
        self.last_updated = iteration_nr

    def _get_total_coverage(self, include_boundaries: bool = False) -> float:
        """Mean JS distance of the accumulated distribution to the reference, over layers."""
        if include_boundaries:
            sli = np.s_[...]
        else:
            sli = np.s_[..., 1:-1]

        distances = []
        for layer_index, layer in enumerate(self.inp_act):
            reduced = np.sum(layer, axis=0)
            cur_total = np.add(self.total_act_dist[layer_index], reduced)
            distances.append(
                jensenshannon(
                    cur_total[sli].flatten(),
                    self.comparison_dist[layer_index][sli].flatten(),
                )
            )
        return float(np.mean(np.array(distances)))

    def _get_batch_coverage(self, include_boundaries: bool = False) -> np.ndarray:
        """Mean JS distance of each batch's distribution to the reference, over layers."""
        if include_boundaries:
            sli = np.s_[...]
        else:
            sli = np.s_[..., 1:-1]

        number_of_seeds = self.inp_act[0].shape[0]
        number_of_batches = int(number_of_seeds / self.pool_batch_sz)
        distances = np.zeros(number_of_batches)

        for batch_ind in range(number_of_batches):
            layer_dists = []
            for layer_ind, layer in enumerate(self.inp_act):
                reduced = np.sum(
                    layer[
                        batch_ind * self.pool_batch_sz : (batch_ind * self.pool_batch_sz)
                        + self.pool_batch_sz
                    ][sli],
                    axis=0,
                )
                layer_dists.append(
                    jensenshannon(
                        reduced.flatten(),
                        self.comparison_dist[layer_ind][sli].flatten(),
                    )
                )
            layer_dists = [1 if math.isnan(val) else val for val in layer_dists]
            distances[batch_ind] = np.mean(np.array(layer_dists))
        return distances

    def get_coverage(self, cur_iteration_nr: int, cov_type: str) -> float | np.ndarray:
        """Returns the requested coverage for the current iteration.

        Args:
            cur_iteration_nr (int): The current iteration number.
            cov_type (str): One of ``total``, ``batch``, ``totalWithBoundary``,
                ``batchWithBoundary``.

        Returns:
            float | np.ndarray: Total coverage (float) or per-batch coverage (array).
        """
        assert cur_iteration_nr == self.last_updated
        if cov_type == "total":
            return self._get_total_coverage()
        elif cov_type == "batch":
            return self._get_batch_coverage()
        elif cov_type == "totalWithBoundary":
            return self._get_total_coverage(include_boundaries=True)
        elif cov_type == "batchWithBoundary":
            return self._get_batch_coverage(include_boundaries=True)
        else:
            raise ValueError(f"Coverage type {cov_type} not implemented for this class.")
