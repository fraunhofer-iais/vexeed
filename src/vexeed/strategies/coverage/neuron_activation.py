"""Neuron activation coverage metric."""

from __future__ import annotations

from typing import Literal, cast

import numpy as np
import torch
from pydantic import Field

from vexeed.interfaces.coverage import BaseCoverageSpec, NNCoverage
from vexeed.registry import coverage


@coverage.register("neuron_activation")
class NeuronActivationCoverage(NNCoverage[Literal["new", "total", "batch"]]):
    """Implements the Neuron Activation Coverage."""

    class Spec(BaseCoverageSpec):
        """Specification for the neuron activation coverage."""

        style: Literal["neuron_activation"]
        coverage_type: Literal["new", "total", "batch"]
        coverage_threshold: float = Field(description="Activation threshold for neuron activation.")
        alias: str | None = None

    def __init__(
        self,
        spec: NeuronActivationCoverage.Spec,
        model,
        data_store,
        pool_batch_size: int,
        random_seed: int,
        **kwargs,
    ) -> None:
        """Initialises the NeuronActivationCoverage.

        Args:
            spec (NeuronActivationCoverage.Spec): Coverage specification.
            model (Any): The model under test.
            data_store (DataStore): Unused; accepted for a uniform constructor signature.
            pool_batch_size (int): Number of seeds per pool batch.
            random_seed (int): Unused; accepted for a uniform constructor signature.
            **kwargs: Ignored.
        """
        super().__init__(spec, model, pool_batch_size)
        self.thresh = spec.coverage_threshold

    def __str__(self) -> str:
        return f"NeuronActivationCoverage_{self.thresh}"

    def update_activations(
        self, inp: list[torch.Tensor] | list[np.ndarray], iteration_nr: int, **kwargs
    ) -> None:
        """Stores the new activations and merges the previous ones into the total coverage.

        Args:
            inp (list[torch.Tensor] | list[np.ndarray]): Activations per layer.
            iteration_nr (int): The current iteration number.
            **kwargs: Ignored.
        """
        if torch.is_tensor(inp[0]):
            inp = cast(list[torch.Tensor], inp)
            inp = NNCoverage._torch_to_numpy(inp)
        else:
            inp = cast(list[np.ndarray], inp)

        if self.inp_act is not None:
            above_thresh = []
            for layer in self.inp_act:
                above_thresh.append(np.max(np.where(layer >= self.thresh, 1, 0), 0))
            for ind, new_layer in enumerate(above_thresh):
                self.total_act[ind] = np.maximum(self.total_act[ind], new_layer)
        else:
            self.inp_act = inp
            self.total_act = []
            for layer in inp:
                self.total_act.append(np.zeros_like(layer[0]))
            self.last_updated = iteration_nr
            return

        self.inp_act = inp
        self.last_updated = iteration_nr

    def get_total_coverage(self) -> float:
        """Returns the fraction of neurons activated so far, incl. the current activations."""
        nr_bigger_thresh = 0
        nr_neurons = 0
        for layer_total, layer_inp in zip(self.total_act, self.inp_act):
            inp_acts_for_layer = np.max(np.where(layer_inp >= self.thresh, 1, 0), axis=0)
            total_acts_for_layer = np.maximum(layer_total, inp_acts_for_layer)
            nr_bigger_thresh += np.sum(total_acts_for_layer)
            nr_neurons += layer_total.size
        return nr_bigger_thresh / nr_neurons

    def get_new_coverage(self) -> np.ndarray:
        """Returns the per-batch fraction of neurons newly activated relative to the total."""
        number_of_seeds = self.inp_act[0].shape[0]
        number_of_batches = int(number_of_seeds / self.pool_batch_sz)
        new_coverages = np.zeros(number_of_batches)

        for batch_ind in range(number_of_batches):
            new_activated = 0
            total_neurons = 0
            for inp_layer, total_layer in zip(self.inp_act, self.total_act):
                batch_inp_layer = np.max(
                    np.where(
                        inp_layer[
                            batch_ind * self.pool_batch_sz : (batch_ind * self.pool_batch_sz)
                            + self.pool_batch_sz
                        ]
                        >= self.thresh,
                        1,
                        0,
                    ),
                    0,
                )
                total_neurons += total_layer.size
                new_activated += np.sum(np.maximum(total_layer, batch_inp_layer)) - np.sum(
                    total_layer
                )
            new_coverages[batch_ind] = new_activated / total_neurons
        return new_coverages

    def get_batch_coverage(self) -> np.ndarray:
        """Returns the per-batch fraction of neurons activated by that batch alone."""
        number_of_seeds = self.inp_act[0].shape[0]
        number_of_batches = int(number_of_seeds / self.pool_batch_sz)
        coverages = np.zeros(number_of_batches)

        for batch_ind in range(number_of_batches):
            activated = 0
            total_neurons = 0
            for inp_layer in self.inp_act:
                total_neurons += inp_layer.size / inp_layer.shape[0]
                activated += np.sum(
                    np.max(
                        np.where(
                            inp_layer[
                                batch_ind * self.pool_batch_sz : (batch_ind * self.pool_batch_sz)
                                + self.pool_batch_sz
                            ]
                            >= self.thresh,
                            1,
                            0,
                        ),
                        0,
                    )
                )
            coverages[batch_ind] = activated / total_neurons
        return coverages

    def get_coverage(self, cur_iteration_nr: int, cov_type: str) -> float | np.ndarray:
        """Returns the requested coverage for the current iteration.

        Args:
            cur_iteration_nr (int): The current iteration number.
            cov_type (str): One of ``total``, ``new``, ``batch``.

        Returns:
            float | np.ndarray: Total coverage (float) or per-batch coverage (array).
        """
        assert cur_iteration_nr == self.last_updated
        if cov_type == "total":
            return self.get_total_coverage()
        elif cov_type == "new":
            return self.get_new_coverage()
        elif cov_type == "batch":
            return self.get_batch_coverage()
        else:
            raise ValueError(f"Coverage type {cov_type} not implemented for this class.")
