"""Interfaces and base specs for seed population builders and initial seed selection."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from vexeed.utils.strict_model import StrictSpec

if TYPE_CHECKING:
    from vexeed.core.seed import FuzzingSeed
    from vexeed.utils.cache_manager import CacheManager

from pydantic import Field

from vexeed.utils.helper import get_seed_from_time

# ==============================================================================
# Spec bases
# ==============================================================================


class InitialSeedSelectionSpec(StrictSpec):
    """Base fields shared by all seed selection spec variants.

    Every concrete spec must declare ``type`` as a ``Literal`` and may
    override ``requires_embedding`` to ``True`` when the strategy needs
    dimensionality-reduced embeddings.
    """

    type: str
    requires_embedding: bool = False


class SeedPopulationBuilderSpec(StrictSpec):
    """Base spec for all seed population builder variants.

    Every concrete spec must declare ``modality`` as a ``Literal`` and may
    add further configuration fields.

    Used as the ``Annotated`` base type in ``SeedPool.Spec`` so Pylance
    can resolve the common ``modality`` discriminator field, and so the
    ``seed_population_builder`` registry tagged-union dispatches correctly.
    """

    modality: str

    random_seed: int = Field(
        default_factory=get_seed_from_time,
        ge=0,
        description=(
            "Random seed used only for initial seed-population selection. "
            "It does not control fuzzing mutations, coverage, or pool replacement."
        ),
    )


# ==============================================================================
# Builder interface
# ==============================================================================


class SeedPopulationBuilderInterface(ABC):
    """Modality-agnostic interface for seed population builders.

    A concrete builder is responsible for:
      - Fetching and filtering corpus data from the data store.
      - Running (or loading cached) model predictions and embeddings.
      - Wrapping raw corpus items into ``FuzzingSeed`` objects via the
        correct ``Resource`` subtype for its modality.
      - Exposing shared helpers (quota calculation, batch reshaping) to
        every selection strategy without duplication.

    Works for any input modality:
        text, images, vectors, segmentation masks, audio, time-series, …

    Implementors must
    ------------------
    - Set ``rng``, ``cache``, ``_nr``, ``_batch_size``, ``_hist_len`` as
      instance attributes inside ``__init__``.
    - Provide a concrete implementation for every ``@abstractmethod`` below.
    - NOT override ``_calculate_label_quotas`` or ``_reshape_batches``; they
      are intentionally concrete and shared.
    """

    # ------------------------------------------------------------------
    # Required instance attributes
    # ------------------------------------------------------------------

    rng: np.random.Generator
    cache: CacheManager
    _nr: int
    _batch_size: int
    _hist_len: int

    # ------------------------------------------------------------------
    # Abstract — data / modality fetching
    # ------------------------------------------------------------------

    @abstractmethod
    def fetch_data(self, requested: list[str]) -> pd.DataFrame:
        """Load, filter, and assemble corpus data into a flat DataFrame."""
        ...

    # ------------------------------------------------------------------
    # Abstract — model inference
    # ------------------------------------------------------------------

    @abstractmethod
    def _get_or_compute_predictions(
        self,
        corpus_values: list[Any],
        corpus_hash: str,
    ) -> pd.DataFrame:
        """Return cached or freshly computed model predictions for corpus items."""
        ...

    # ------------------------------------------------------------------
    # Abstract — embeddings and dimensionality reduction
    # ------------------------------------------------------------------

    @abstractmethod
    def _get_or_compute_raw_embeddings(
        self,
        values: list[Any],
        meta: dict[str, Any],
    ) -> np.ndarray:
        """Return cached or freshly computed high-dimensional embeddings."""
        ...

    @abstractmethod
    def _compute_reduced_embeddings(
        self,
        corpus_values: list[Any],
        embedder_id: str,
        corpus_hash: str,
    ) -> np.ndarray:
        """Compute dimensionality-reduced embeddings for the full corpus."""
        ...

    # ------------------------------------------------------------------
    # Abstract — seed construction
    # ------------------------------------------------------------------

    @abstractmethod
    def _make_seed(self, value: Any, label: str, prob: float) -> FuzzingSeed:
        """Wrap a single corpus item into a ``FuzzingSeed``."""
        ...

    # ------------------------------------------------------------------
    # Abstract — orchestration entry point
    # ------------------------------------------------------------------

    @abstractmethod
    def create_initial_seeds(
        self,
        nr_of_seeds_to_create: int,
        mutation_history_depth: int,
        batchsize_to_create: int,
    ) -> np.ndarray:
        """Set internal state and delegate to the configured strategy."""
        ...

    # ------------------------------------------------------------------
    # Concrete — shared across ALL modalities and strategies
    # ------------------------------------------------------------------

    def _calculate_label_quotas(
        self,
        labels: list[str],
        total_target: int,
    ) -> dict[str, int]:
        """Distribute ``total_target`` seeds evenly across unique labels.

        Args:
            labels:       Complete list of ground-truth labels in the filtered corpus.
            total_target: Total number of seeds to allocate.

        Returns:
            Dict mapping each unique label → its integer seed quota.
        """
        unique_labels = list(set(labels))
        count = len(unique_labels)
        if count == 0:
            return {}

        base_quota = total_target // count
        remainder = total_target % count

        quotas = {lab: base_quota for lab in unique_labels}
        for i in range(remainder):
            quotas[unique_labels[i]] += 1

        return quotas

    def _reshape_batches(self, arr: np.ndarray) -> np.ndarray:
        """Reshape a flat seed array into ``(n_batches, batch_size)``.

        Args:
            arr: 1-D object array of ``FuzzingSeed`` instances.

        Returns:
            np.ndarray of shape ``(n_batches, batch_size)``, dtype ``object``.
        """
        n = len(arr)
        if n < self._batch_size:
            warnings.warn(
                f"Found fewer seeds ({n}) than batch_size ({self._batch_size}). "
                "Padding with last element to complete one batch."
            )
            if n == 0:
                return np.empty((0, self._batch_size), dtype=object)

            padding = [arr[-1]] * (self._batch_size - n)
            arr = np.concatenate([arr, padding])
            n = len(arr)

        usable_len = (n // self._batch_size) * self._batch_size
        return arr[:usable_len].reshape((usable_len // self._batch_size, self._batch_size))


# ==============================================================================
# Strategy interface
# ==============================================================================


class InitialSeedSelectionStrategy(ABC):
    """Abstract base class for initial seed selection strategies.

    Strategies are intentionally thin: they contain only selection logic
    and delegate ALL data access, caching, model inference, and seed
    construction to the builder.
    """

    @abstractmethod
    def select(self, builder: SeedPopulationBuilderInterface) -> np.ndarray:
        """Select seeds from the corpus and return them in batch layout.

        Args:
            builder: Fully configured builder.

        Returns:
            np.ndarray of shape ``(n_batches, batch_size)``, dtype ``object``.
        """
        ...
