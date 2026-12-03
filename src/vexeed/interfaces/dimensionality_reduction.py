"""Interface and base spec for dimensionality reduction strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from vexeed.utils.strict_model import StrictSpec


class DimensionalityReductionSpec(StrictSpec):
    """Base fields shared by all dimensionality reduction spec variants.

    Used as the ``Annotated`` base type so Pylance can resolve the
    common ``type`` discriminator.
    """

    type: str


class DimensionalityReductionStrategy(ABC):
    """Abstract base class for dimensionality reduction strategies.

    Concrete implementations must be registered with
    ``registry.dimensionality_reduction`` and must accept
    ``(spec, cache: CacheManager)`` as their constructor signature.
    """

    @abstractmethod
    def ensure_fitted(
        self,
        dataset_embeddings: np.ndarray,
        dataset_hash: str,
        embed_model_name: str,
    ) -> None:
        """Fits the DR model on the provided embeddings, or loads it from cache.

        Args:
            dataset_embeddings (np.ndarray): Embeddings to fit on.
            dataset_hash (str): Stable hash of the dataset for cache disambiguation.
            embed_model_name (str): Embedding model identifier for cache disambiguation.
        """

    @abstractmethod
    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Projects embeddings into the learned low-dimensional space.

        :meth:`ensure_fitted` must be called before this method.

        Args:
            embeddings (np.ndarray): Embedding matrix to reduce.

        Returns:
            np.ndarray: Reduced embedding matrix.

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
