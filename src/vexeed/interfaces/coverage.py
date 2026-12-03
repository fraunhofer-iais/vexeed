"""Interface and base spec for neural-network coverage metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import numpy as np
import torch
from pydantic import Field

from vexeed.utils.strict_model import StrictSpec

coverageTypes = TypeVar("coverageTypes")


class BaseCoverageSpec(StrictSpec):
    """Minimum contract every coverage spec must satisfy."""

    style: str = Field(description="Registry key identifying the coverage type.")
    coverage_type: str = Field(description="Coverage type identifier for alias registration.")
    alias: str | None = Field(default=None, description="Optional alias for this coverage.")


class NNCoverage(ABC, Generic[coverageTypes]):
    """Base class for computing coverages for Neural Networks."""

    def __init__(self, spec, model, pool_batch_size: int) -> None:
        """Initialises the NNCoverage.

        Args:
            spec (BaseCoverageSpec): Coverage specification.
            model (Any): The model under test.
            pool_batch_size (int): Number of seeds per pool batch.
        """
        super().__init__()
        self.inp_act = None
        self.pool_batch_sz = pool_batch_size
        self.model = model
        self.ff_alias = {}
        self.last_updated = None

    def update_activations(
        self,
        inp: list[torch.Tensor] | list[np.ndarray],
        iteration_nr: int,
        **kwargs,
    ) -> None:
        """Stores the latest layer activations (converted to NumPy).

        Args:
            inp (list[torch.Tensor] | list[np.ndarray]): Activations per layer.
            iteration_nr (int): The current iteration number.
            **kwargs: Additional context used by subclasses.
        """
        if torch.is_tensor(inp[0]):
            inp = NNCoverage._torch_to_numpy(inp)
        self.inp_act = inp
        self.last_updated = iteration_nr

    def add_ff_alias(self, alias: str, cov_type: coverageTypes) -> None:
        """Registers an alias under which fitness functions can access a coverage type.

        Args:
            alias (str): The alias name.
            cov_type (coverageTypes): The coverage type the alias refers to.
        """
        self.ff_alias[cov_type] = alias

    @staticmethod
    def _torch_to_numpy(inp: list[torch.Tensor]) -> list[np.ndarray]:
        """Converts a list of tensors to NumPy arrays."""
        return [layer.cpu().detach().numpy() for layer in inp]

    @abstractmethod
    def get_coverage(self, cur_iteration_nr: int, cov_type: str) -> float | np.ndarray:
        """Returns the requested coverage for the current iteration.

        Args:
            cur_iteration_nr (int): The current iteration number.
            cov_type (str): The coverage type to compute.

        Returns:
            float | np.ndarray: The coverage value(s).
        """
        pass
