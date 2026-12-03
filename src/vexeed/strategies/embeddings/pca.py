"""PCA dimensionality reduction strategy."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import vexeed.registry as registry
from vexeed.interfaces.dimensionality_reduction import (
    DimensionalityReductionSpec,
    DimensionalityReductionStrategy,
)
from vexeed.utils.cache_manager import CacheKey, CacheManager


@registry.dimensionality_reduction.register("PCA")
class PCADimensionalityReduction(DimensionalityReductionStrategy):
    """Dimensionality reduction strategy using Principal Component Analysis."""

    class Spec(DimensionalityReductionSpec):
        """Specification for the PCA dimensionality reduction."""

        type: Literal["PCA"]
        normalize: bool = False
        random_state: int = Field(ge=0)
        n_dimensions: int | None = Field(default=None, gt=0)
        variance_threshold: float | None = Field(default=None, ge=0.0, le=1.0)

        @model_validator(mode="after")
        def validate_pca_params(self) -> PCADimensionalityReduction.Spec:
            """Ensures exactly one of ``n_dimensions`` or ``variance_threshold`` is set."""
            if self.n_dimensions is None and self.variance_threshold is None:
                raise ValueError("PCA requires either n_dimensions or variance_threshold.")
            if self.n_dimensions is not None and self.variance_threshold is not None:
                raise ValueError("Cannot set both n_dimensions and variance_threshold.")
            return self

    def __init__(self, spec: PCADimensionalityReduction.Spec, cache: CacheManager) -> None:
        """Initialises the PCA strategy.

        Args:
            spec (Spec): PCA configuration (dimensions or variance threshold).
            cache (CacheManager): Cache manager for persisting the fitted model.
        """
        self.spec = spec
        self.cache = cache
        self._fitted = False
        self._dr_model: PCA | None = None
        self._scaler: StandardScaler | None = None
        self._namespace = "dr_models"
        self._dr_cache_key: CacheKey | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_meta(self, dataset_hash: str, embed_model_name: str) -> dict:
        """Builds the cache metadata identifying the fitted model."""
        return {
            "dataset_hash": dataset_hash,
            "embedding_model": embed_model_name,
            "dr_spec": {
                "type": self.spec.type,
                "n_dimensions": self.spec.n_dimensions,
                "variance_threshold": self.spec.variance_threshold,
                "normalize": self.spec.normalize,
                "random_state": self.spec.random_state,
            },
        }

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def ensure_fitted(
        self,
        dataset_embeddings: np.ndarray,
        dataset_hash: str,
        embed_model_name: str,
    ) -> None:
        """Fits PCA on ``dataset_embeddings``, or loads a cached model.

        Args:
            dataset_embeddings (np.ndarray): Raw embeddings to fit on.
            dataset_hash (str): Corpus fingerprint used for cache keying.
            embed_model_name (str): Embedding model identifier for cache keying.
        """
        meta = self._build_meta(dataset_hash, embed_model_name)
        self._dr_cache_key = self.cache.make_key(self._namespace, meta)

        if self.cache.exists(self._dr_cache_key):
            bundle = self.cache.load(self._dr_cache_key, meta)
            if bundle is not None:
                self._dr_model, self._scaler = bundle
                self._fitted = True
                return

        X = np.asarray(dataset_embeddings)

        if self.spec.variance_threshold is not None:
            # Two-pass: first determine how many components exceed the threshold.
            probe = PCA(n_components=None, whiten=False, random_state=self.spec.random_state)
            probe.fit(X)
            n_keep = max(
                1, int(np.sum(probe.explained_variance_ratio_ > self.spec.variance_threshold))
            )
            dr_model: PCA = PCA(
                n_components=n_keep, whiten=False, random_state=self.spec.random_state
            )
            dr_model.fit(X)
        else:
            dr_model = PCA(
                n_components=int(self.spec.n_dimensions),  # type: ignore[arg-type]
                whiten=False,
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
        """Reduces embeddings using the fitted PCA model.

        Args:
            embeddings (np.ndarray): Embedding matrix to reduce.

        Returns:
            np.ndarray: Reduced embedding matrix.

        Raises:
            RuntimeError: If :meth:`ensure_fitted` has not been called.
        """
        if not self._fitted:
            raise RuntimeError(
                "PCADimensionalityReduction is not fitted. Call ensure_fitted first."
            )
        assert self._dr_model is not None
        reduced = self._dr_model.transform(np.asarray(embeddings))
        if self._scaler is not None:
            reduced = self._scaler.transform(reduced)
        return reduced
