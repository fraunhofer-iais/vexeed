"""UMAP dimensionality reduction strategy."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field
from sklearn.preprocessing import StandardScaler

import vexeed.registry as registry
from vexeed.interfaces.dimensionality_reduction import (
    DimensionalityReductionSpec,
    DimensionalityReductionStrategy,
)
from vexeed.utils.cache_manager import CacheKey, CacheManager

try:
    from umap import UMAP

    _HAS_UMAP = True
except Exception:
    _HAS_UMAP = False


@registry.dimensionality_reduction.register("UMAP")
class UMAPDimensionalityReduction(DimensionalityReductionStrategy):
    """Dimensionality reduction strategy using UMAP."""

    class Spec(DimensionalityReductionSpec):
        """Specification for the UMAP dimensionality reduction."""

        type: Literal["UMAP"]
        normalize: bool = False
        random_state: int = Field(ge=0)
        n_dimensions: int = Field(gt=0)

    def __init__(self, spec: UMAPDimensionalityReduction.Spec, cache: CacheManager) -> None:
        """Initialises the UMAP strategy.

        Args:
            spec (Spec): UMAP configuration.
            cache (CacheManager): Cache manager for persisting the fitted model.
        """
        self.spec = spec
        self.cache = cache
        self._fitted = False
        self._dr_model = None
        self._scaler: StandardScaler | None = None
        self._namespace = "dr_models"
        self._dr_cache_key: CacheKey | None = None

    def _build_meta(self, dataset_hash: str, embed_model_name: str) -> dict:
        """Builds the cache metadata identifying the fitted model."""
        return {
            "dataset_hash": dataset_hash,
            "embedding_model": embed_model_name,
            "dr_spec": {
                "type": self.spec.type,
                "n_dimensions": self.spec.n_dimensions,
                "normalize": self.spec.normalize,
                "random_state": self.spec.random_state,
            },
        }

    def ensure_fitted(
        self,
        dataset_embeddings: np.ndarray,
        dataset_hash: str,
        embed_model_name: str,
    ) -> None:
        """Fits UMAP on ``dataset_embeddings``, or loads a cached model.

        Args:
            dataset_embeddings (np.ndarray): Raw embeddings to fit on.
            dataset_hash (str): Corpus fingerprint used for cache keying.
            embed_model_name (str): Embedding model identifier for cache keying.

        Raises:
            ImportError: If umap-learn is not installed.
        """
        if not _HAS_UMAP:
            raise ImportError("UMAP is not installed. Please install 'umap-learn'.")

        meta = self._build_meta(dataset_hash, embed_model_name)
        self._dr_cache_key = self.cache.make_key(self._namespace, meta)

        if self.cache.exists(self._dr_cache_key):
            bundle = self.cache.load(self._dr_cache_key, meta)
            if bundle is not None:
                self._dr_model, self._scaler = bundle
                self._fitted = True
                return

        X = np.asarray(dataset_embeddings)
        dr_model = UMAP(
            n_components=int(self.spec.n_dimensions),
            random_state=self.spec.random_state,
        )
        dr_model.fit(X)

        scaler: StandardScaler | None = None
        if self.spec.normalize:
            scaler = StandardScaler()
            scaler.fit(dr_model.transform(X))

        self._dr_model = dr_model
        self._scaler = scaler
        self._fitted = True
        self.cache.save(self._dr_cache_key, (self._dr_model, self._scaler), meta)

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Reduces embeddings using the fitted UMAP model.

        Args:
            embeddings (np.ndarray): Embedding matrix to reduce.

        Returns:
            np.ndarray: Reduced embedding matrix.

        Raises:
            RuntimeError: If :meth:`ensure_fitted` has not been called.
        """
        if not self._fitted:
            raise RuntimeError(
                "UMAPDimensionalityReduction is not fitted. Call ensure_fitted first."
            )
        assert self._dr_model is not None
        reduced = self._dr_model.transform(np.asarray(embeddings))
        if self._scaler is not None:
            reduced = self._scaler.transform(reduced)
        return reduced
