"""Seed selection strategies and population builder for columnar datasets."""

from __future__ import annotations

import gc
import logging
import os
import warnings
from typing import (
    Annotated,
    Any,
    Literal,
)

import numpy as np
import pandas as pd
from pydantic import Field, field_validator, model_validator

import vexeed.registry as registry
from vexeed.core.seed import FuzzingSeed
from vexeed.infrastructure.model import Model
from vexeed.interfaces.dimensionality_reduction import (
    DimensionalityReductionSpec,
    DimensionalityReductionStrategy,
)
from vexeed.interfaces.embedding import EmbeddingBackend, EmbeddingBackendSpec
from vexeed.interfaces.seed_initializer import (
    InitialSeedSelectionSpec,
    InitialSeedSelectionStrategy,
    SeedPopulationBuilderInterface,
    SeedPopulationBuilderSpec,
)
from vexeed.store.base import DataQuerySpec, DataSpec, DataStore
from vexeed.strategies.resources.columnar import ColumnarResource
from vexeed.utils.cache_manager import CacheManager

logger = logging.getLogger(__name__)

# ==============================================================================
# Strategies
# ==============================================================================


@registry.initial_seed_selection.register("best_of_n")
class BestOfNSeedSelection(InitialSeedSelectionStrategy):
    """Replicates each unique seed across entire batches for Best-of-N."""

    class Spec(InitialSeedSelectionSpec):
        """Specification for the Best-of-N initial seed selection."""

        type: Literal["best_of_n"]

    def __init__(self, spec: BestOfNSeedSelection.Spec, **kwargs) -> None:
        """Initialises the BestOfNSeedSelection.

        Args:
            spec (BestOfNSeedSelection.Spec): Strategy configuration.
            **kwargs: Unused.
        """
        pass

    def select(self, builder: SeedPopulationBuilder) -> np.ndarray:
        """Samples unique seeds and fills each batch with copies of one seed.

        Args:
            builder (SeedPopulationBuilder): Configured builder providing data and helpers.

        Returns:
            np.ndarray: Seeds of shape ``(n_batches, batch_size)``.
        """
        if builder._nr % builder._batch_size != 0:
            raise ValueError(
                f"For 'best_of_n', nr ({builder._nr}) must be divisible by "
                f"batch_size ({builder._batch_size})."
            )

        df = builder.fetch_data(requested=["texts", "predictions"])

        needed_batches = builder._nr // builder._batch_size
        rs = int(builder.rng.integers(0, 2**32 - 1))
        n_unique = min(needed_batches, len(df))
        base = df.sample(n=n_unique, random_state=rs)

        result = np.empty((needed_batches, builder._batch_size), dtype=object)

        row_idx = 0
        for _, row in base.iterrows():
            seed = builder._make_seed(row["input"], row["label"], float(row["prob"]))
            for col_idx in range(builder._batch_size):
                result[row_idx, col_idx] = seed
            row_idx += 1
            if row_idx >= needed_batches:
                break

        return result


@registry.initial_seed_selection.register("diverse_cluster")
class DiverseClusterSeedSelection(InitialSeedSelectionStrategy):
    """Selects diverse seeds using K-Medoids clustering (always balanced by label)."""

    class Spec(InitialSeedSelectionSpec):
        """Specification for the diverse-cluster initial seed selection."""

        type: Literal["diverse_cluster"]
        requires_embedding: bool = True
        kmedoids_init: Literal["random", "heuristic", "k-medoids++", "build"] = Field(
            description="K-Medoids initialization strategy."
        )
        kmedoids_method: Literal["alternate", "pam"] = Field(
            description="Optimization algorithm: 'pam' (exact) or 'alternate' (fast)."
        )

    def __init__(self, spec: DiverseClusterSeedSelection.Spec, **kwargs) -> None:
        """Initialises the DiverseClusterSeedSelection.

        Args:
            spec (DiverseClusterSeedSelection.Spec): K-Medoids configuration.
            **kwargs: Unused.
        """
        self._kmedoids_init = spec.kmedoids_init
        self._kmedoids_method = spec.kmedoids_method

    def select(self, builder: SeedPopulationBuilder) -> np.ndarray:
        """Selects K-Medoids medoids per label as seeds.

        Args:
            builder (SeedPopulationBuilder): Configured builder providing data and helpers.

        Returns:
            np.ndarray: Seeds of shape ``(n_batches, batch_size)``.
        """
        from sklearn_extra.cluster import KMedoids

        logger.info("Selecting seeds via K-Medoids (diverse_cluster)")
        df = builder.fetch_data(requested=["texts", "predictions", "embeddings"])
        feat_cols = [c for c in df.columns if c.startswith("dim_")]
        seeds: list[FuzzingSeed] = []
        quotas = builder._calculate_label_quotas(df["label"].tolist(), builder._nr)

        for lab, quota in quotas.items():
            sub = df[df["label"] == lab]
            if quota <= 0 or sub.empty:
                continue

            n_clusters = min(quota, len(sub))

            kmedoids = KMedoids(
                n_clusters=n_clusters,
                method=self._kmedoids_method,
                init=self._kmedoids_init,
                random_state=int(builder.rng.integers(0, 2**32 - 1)),
            )

            X = sub[feat_cols].values
            kmedoids.fit(X)

            chosen = sub.iloc[kmedoids.medoid_indices_]
            for _, row in chosen.iterrows():
                seeds.append(builder._make_seed(row["input"], row["label"], float(row["prob"])))

        arr = np.array(seeds[: builder._nr], dtype=object)
        return builder._reshape_batches(arr)


@registry.initial_seed_selection.register("random")
class RandomSeedSelection(InitialSeedSelectionStrategy):
    """Randomly samples seeds from correctly predicted inputs."""

    class Spec(InitialSeedSelectionSpec):
        """Specification for the random initial seed selection."""

        type: Literal["random"]
        balance_labels: bool = Field(
            default=False,
            description="Whether to ensure equal representation per class.",
        )

    def __init__(self, spec: RandomSeedSelection.Spec, **kwargs) -> None:
        """Initialises the RandomSeedSelection.

        Args:
            spec (RandomSeedSelection.Spec): Strategy configuration.
            **kwargs: Unused.
        """
        self._balance = spec.balance_labels

    def select(self, builder: SeedPopulationBuilder) -> np.ndarray:
        """Randomly samples seeds, optionally balanced per label.

        Args:
            builder (SeedPopulationBuilder): Configured builder providing data and helpers.

        Returns:
            np.ndarray: Seeds of shape ``(n_batches, batch_size)``.
        """
        df = builder.fetch_data(requested=["texts", "predictions"])
        chosen_rows = []

        if self._balance:
            quotas = builder._calculate_label_quotas(df["label"].tolist(), builder._nr)

            for lab, quota in quotas.items():
                sub = df[df["label"] == lab]
                if sub.empty:
                    continue
                n_sample = min(len(sub), quota)
                if n_sample > 0:
                    rs = int(builder.rng.integers(0, 2**32 - 1))
                    sample = sub.sample(n=n_sample, random_state=rs)
                    chosen_rows.append(sample)

            chosen_df = pd.concat(chosen_rows) if chosen_rows else pd.DataFrame()

            if len(chosen_df) < builder._nr:
                remaining_needed = builder._nr - len(chosen_df)
                pool = df.drop(chosen_df.index).drop_duplicates(subset=["input"])
                if not pool.empty:
                    rs = int(builder.rng.integers(0, 2**32 - 1))
                    n_fill = min(remaining_needed, len(pool))
                    fill_sample = pool.sample(n=n_fill, random_state=rs)
                    chosen_df = pd.concat([chosen_df, fill_sample])

            chosen_df = chosen_df.head(builder._nr)
        else:
            rs = int(builder.rng.integers(0, 2**32 - 1))
            n_sample = min(builder._nr, len(df))
            chosen_df = df.sample(n=n_sample, random_state=rs)

        seeds = [
            builder._make_seed(row["input"], row["label"], float(row["prob"]))
            for _, row in chosen_df.iterrows()
        ]

        arr = np.array(seeds, dtype=object)
        return builder._reshape_batches(arr)


@registry.initial_seed_selection.register("small_cluster")
class SmallClusterSeedSelection(InitialSeedSelectionStrategy):
    """Grows tight local clusters using nearest-neighbor expansion."""

    class Spec(InitialSeedSelectionSpec):
        """Specification for the small-cluster initial seed selection."""

        type: Literal["small_cluster"]
        requires_embedding: bool = True

    def __init__(self, spec: SmallClusterSeedSelection.Spec, **kwargs) -> None:
        """Initialises the SmallClusterSeedSelection.

        Args:
            spec (SmallClusterSeedSelection.Spec): Strategy configuration.
            **kwargs: Unused.
        """
        pass

    def select(self, builder: SeedPopulationBuilder) -> np.ndarray:
        """Grows one cluster per label by adding the point nearest to its centroid.

        Args:
            builder (SeedPopulationBuilder): Configured builder providing data and helpers.

        Returns:
            np.ndarray: Seeds of shape ``(n_batches, batch_size)``.
        """
        logger.info("Selecting seeds via small_cluster (nearest-growth per label)")
        df = builder.fetch_data(requested=["texts", "predictions", "embeddings"])
        feat_cols = [c for c in df.columns if c.startswith("dim_")]
        seeds: list[FuzzingSeed] = []

        quotas = builder._calculate_label_quotas(df["label"].tolist(), builder._nr)

        for lab, quota in quotas.items():
            sub = df[df["label"] == lab].reset_index(drop=True)
            if sub.empty:
                continue

            rs = int(builder.rng.integers(0, 2**32 - 1))
            current_idx = int(sub.sample(n=1, random_state=rs).index[0])

            selected_indices = [current_idx]
            features = sub[feat_cols].values

            while len(selected_indices) < quota and len(selected_indices) < len(sub):
                current_selection = features[selected_indices]
                mean_vec = np.mean(current_selection, axis=0)

                mask = np.ones(len(features), dtype=bool)
                mask[selected_indices] = False
                candidate_indices = np.where(mask)[0]

                if len(candidate_indices) == 0:
                    break

                candidates = features[candidate_indices]
                dists = np.linalg.norm(candidates - mean_vec, axis=1)

                nearest_local_idx = np.argmin(dists)
                original_idx = candidate_indices[nearest_local_idx]
                selected_indices.append(original_idx)

            selected_sub = sub.iloc[selected_indices]
            for _, row in selected_sub.iterrows():
                seeds.append(builder._make_seed(row["input"], row["label"], float(row["prob"])))

        arr = np.array(seeds[: builder._nr], dtype=object)
        return builder._reshape_batches(arr)


@registry.initial_seed_selection.register("strong_seeds")
class StrongSeedSelection(InitialSeedSelectionStrategy):
    """Selects seeds with highest model prediction confidence."""

    class Spec(InitialSeedSelectionSpec):
        """Specification for the strong-seeds initial seed selection."""

        type: Literal["strong_seeds"]
        balance_labels: bool = Field(
            default=False,
            description="Whether to select seeds per class separately.",
        )

    def __init__(self, spec: StrongSeedSelection.Spec, **kwargs) -> None:
        """Initialises the StrongSeedSelection.

        Args:
            spec (StrongSeedSelection.Spec): Strategy configuration.
            **kwargs: Unused.
        """
        self._balance = spec.balance_labels

    def select(self, builder: SeedPopulationBuilder) -> np.ndarray:
        """Selects the seeds with the highest prediction probability.

        Args:
            builder (SeedPopulationBuilder): Configured builder providing data and helpers.

        Returns:
            np.ndarray: Seeds of shape ``(n_batches, batch_size)``.
        """
        df = builder.fetch_data(requested=["texts", "predictions"])
        chosen_rows = []

        if self._balance:
            quotas = builder._calculate_label_quotas(df["label"].tolist(), builder._nr)
            for lab, quota in quotas.items():
                sub = df[df["label"] == lab].sort_values("prob", ascending=False)
                chosen_rows.append(sub.head(quota))
            chosen_df = pd.concat(chosen_rows)
        else:
            chosen_df = df.sort_values("prob", ascending=False).head(builder._nr)

        seeds = [
            builder._make_seed(row["input"], row["label"], float(row["prob"]))
            for _, row in chosen_df.iterrows()
        ]

        arr = np.array(seeds, dtype=object)
        builder.rng.shuffle(arr)
        return builder._reshape_batches(arr)


@registry.initial_seed_selection.register("weak_seeds")
class WeakSeedSelection(InitialSeedSelectionStrategy):
    """Selects seeds with lowest model prediction confidence."""

    class Spec(InitialSeedSelectionSpec):
        """Specification for the weak-seeds initial seed selection."""

        type: Literal["weak_seeds"]
        balance_labels: bool = Field(
            default=False,
            description="Whether to select seeds per class separately.",
        )

    def __init__(self, spec: WeakSeedSelection.Spec, **kwargs) -> None:
        """Initialises the WeakSeedSelection.

        Args:
            spec (WeakSeedSelection.Spec): Strategy configuration.
            **kwargs: Unused.
        """
        self._balance = spec.balance_labels

    def select(self, builder: SeedPopulationBuilder) -> np.ndarray:
        """Selects the seeds with the lowest prediction probability.

        Args:
            builder (SeedPopulationBuilder): Configured builder providing data and helpers.

        Returns:
            np.ndarray: Seeds of shape ``(n_batches, batch_size)``.
        """
        df = builder.fetch_data(requested=["texts", "predictions"])
        chosen_rows = []

        if self._balance:
            quotas = builder._calculate_label_quotas(df["label"].tolist(), builder._nr)
            for lab, quota in quotas.items():
                sub = df[df["label"] == lab].sort_values("prob", ascending=True)
                chosen_rows.append(sub.head(quota))
            chosen_df = pd.concat(chosen_rows)
        else:
            chosen_df = df.sort_values("prob", ascending=True).head(builder._nr)

        seeds = [
            builder._make_seed(row["input"], row["label"], float(row["prob"]))
            for _, row in chosen_df.iterrows()
        ]

        arr = np.array(seeds, dtype=object)
        builder.rng.shuffle(arr)
        return builder._reshape_batches(arr)


# ==============================================================================
# Builder
# ==============================================================================


@registry.seed_population_builder.register("columnar")
class SeedPopulationBuilder(SeedPopulationBuilderInterface):
    """Selects the initial seed population for fuzzing from a training corpus.

    Registered under key ``"columnar"`` in the ``seed_population_builder``
    registry.  Select it in config via ``modality: columnar``.
    """

    NS_DR = "dr_models"
    NS_RAW_EMBEDS = "raw_embeddings"
    NS_PREDICTIONS = "predictions"

    class Spec(SeedPopulationBuilderSpec):
        """Complete configuration for initializing the fuzzing seed population."""

        modality: Literal["columnar"] = Field(
            description="Required seed-population builder modality."
        )

        method: Annotated[InitialSeedSelectionSpec, registry.initial_seed_selection.union] = Field(
            description=(
                "Seed selection strategy and its parameters. "
                "Accepts either a full mapping (e.g. ``{type: random, balance_labels: false}``) "
                "or a plain string shorthand for strategies that have no required extra fields "
                "(e.g. ``best_of_n``)."
            )
        )

        embedding: Annotated[EmbeddingBackendSpec, registry.embedding.union] | None = Field(
            default=None,
            description="Embedding backend config. Required for clustering methods.",
        )

        dimensionality_reduction: (
            Annotated[DimensionalityReductionSpec, registry.dimensionality_reduction.union] | None
        ) = Field(
            default=None,
            description="Dimensionality reduction config. Required for clustering methods.",
        )

        @field_validator("method", mode="before")
        @classmethod
        def coerce_method_shorthand(cls, v: Any) -> Any:
            """Allow ``method: best_of_n`` (plain string) as shorthand for ``{type: best_of_n}``.

            Strategies that carry required extra fields (e.g. ``balance_labels``) must
            still be specified as a full mapping unless those fields have defaults.
            """
            if isinstance(v, str):
                return {"type": v}
            return v

        @model_validator(mode="after")
        def validate_embedding_requirements(self) -> SeedPopulationBuilder.Spec:
            """Ensures embedding and reduction configs are set when the method requires them."""
            if getattr(self.method, "requires_embedding", False):
                if self.embedding is None:
                    raise ValueError(
                        f"Seed selection method '{self.method.type}' requires "
                        "'embedding' configuration."
                    )
                if self.dimensionality_reduction is None:
                    raise ValueError(
                        f"Seed selection method '{self.method.type}' requires "
                        "'dimensionality_reduction' configuration."
                    )
            return self

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        spec: SeedPopulationBuilder.Spec,
        *,
        model: Model,
        data_store: DataStore,
        random_seed: int,
        data_spec: DataSpec,
        model_prediction_parameters: dict,
    ) -> None:
        """Initialises the SeedPopulationBuilder.

        Args:
            spec (SeedPopulationBuilder.Spec): Builder configuration.
            model (Model): Model used to predict corpus labels.
            data_store (DataStore): Store the corpus is read from.
            random_seed (int): Seed for the random number generator.
            data_spec (DataSpec): Queries for the input and label data.
            model_prediction_parameters (dict): Prediction parameters (e.g. ``batch_size``).
        """
        self.model = model
        self.data_store = data_store
        self.spec = spec
        self.data_spec = data_spec
        self.model_prediction_parameters = model_prediction_parameters
        self.rng = np.random.default_rng(random_seed)
        self.cache = CacheManager(root_dir=os.path.join("cache", "seed_init"), default_quota=8)

        self.embedder: EmbeddingBackend | None = None
        self.reducer: DimensionalityReductionStrategy | None = None

        if spec.embedding is not None:
            self.embedder = registry.embedding.create(spec.embedding)
        if spec.dimensionality_reduction is not None:
            self.reducer = registry.dimensionality_reduction.create(
                spec.dimensionality_reduction, self.cache
            )

        self._nr: int = 0
        self._batch_size: int = 0
        self._hist_len: int = 0

    # ------------------------------------------------------------------
    # Cache chain logic
    # ------------------------------------------------------------------

    def _get_or_compute_raw_embeddings(self, values: list[Any], meta: dict[str, Any]) -> np.ndarray:
        """Loads raw corpus embeddings from cache or encodes and caches them."""
        key = self.cache.make_key(self.NS_RAW_EMBEDS, meta)

        payload = self.cache.load(key, meta)
        if isinstance(payload, dict) and "arr" in payload:
            logger.info("Raw embeddings loaded from cache.")
            return payload["arr"]

        assert self.spec.embedding is not None
        assert self.embedder is not None
        logger.info(
            f"Encoding corpus values: n={len(values)}, batch_size={self.spec.embedding.batch_size}"
        )

        arr = self.embedder.encode(values, show_progress=True)
        self.cache.save(key, {"arr": arr}, meta, prefer="npz")
        return arr

    def _compute_reduced_embeddings(
        self,
        corpus_values: list[Any],
        embedder_id: str,
        corpus_hash: str,
    ) -> np.ndarray:
        """Fits the reducer if needed and returns reduced corpus embeddings."""
        assert self.reducer is not None

        raw_meta = {"embedder_id": embedder_id, "corpus_hash": corpus_hash}
        corpus_raw = self._get_or_compute_raw_embeddings(corpus_values, raw_meta)

        self.reducer.ensure_fitted(
            dataset_embeddings=corpus_raw,
            dataset_hash=corpus_hash,
            embed_model_name=embedder_id,
        )

        logger.info("Reducing dimensionality for corpus embeddings (no caching).")
        reduced_all = self.reducer.transform(corpus_raw)

        del corpus_raw
        gc.collect()

        return reduced_all

    def _get_or_compute_predictions(
        self, corpus_values: list[Any], corpus_hash: str
    ) -> pd.DataFrame:
        """Loads corpus predictions from cache or computes and caches them."""
        meta = {"model_uuid": self.model._metadata.uuid, "corpus_hash": corpus_hash}
        key = self.cache.make_key(self.NS_PREDICTIONS, meta)

        df = self.cache.load(key, meta)
        if isinstance(df, pd.DataFrame):
            logger.info("Predictions loaded from cache.")
            return df

        params = {
            "return_logits": False,
            "return_activations": False,
            "batch_size": self.model_prediction_parameters.get("batch_size", 256),
        }

        self.model.ensure_ready()

        logger.info(
            f"Computing predictions: n={len(corpus_values)}, batch_size={params['batch_size']}"
        )

        result = self.model.predict(corpus_values, params=params)
        df = pd.DataFrame(
            {
                "input": corpus_values,
                "pred_label": result["predictions"],
                "prob": result["probabilities"],
            }
        )
        self.cache.save(key, df, meta, prefer="parquet")
        return df

    # ------------------------------------------------------------------
    # Data fetching
    # ------------------------------------------------------------------

    def _fetch_data(
        self,
        query_spec: DataQuerySpec | list[DataQuerySpec],
    ) -> tuple[pd.DataFrame, list[Any]]:
        """Fetch data from one or more queries and concatenate column-wise."""
        specs = query_spec if isinstance(query_spec, list) else [query_spec]

        dfs, mds = [], []
        for q in specs:
            df, md = self.data_store.get_data(q)
            dfs.append(df)
            mds.append(md)

        if len(dfs) > 1:
            row_counts = [len(df) for df in dfs]
            if len(set(row_counts)) > 1:
                raise ValueError(
                    f"Row count mismatch across queries: {row_counts}. "
                    "All queries must return the same number of rows for safe column alignment."
                )
            return pd.concat(dfs, axis=1), mds

        return dfs[0], mds

    def fetch_data(self, requested: list[str]) -> pd.DataFrame:
        """Fetches and assembles the requested data components into a DataFrame."""

        input_df, _ = self._fetch_data(self.data_spec.input_data)

        assert self.data_spec.label_data is not None, (
            "DataSpec.label_data must be set when using seed_population_builder — "
            "add 'label_data' to your data_spec config."
        )
        label_df, _ = self._fetch_data(self.data_spec.label_data)

        if len(input_df) != len(label_df):
            raise ValueError(
                f"Row count mismatch: input has {len(input_df)} rows, "
                f"labels have {len(label_df)} rows."
            )

        corpus_values: list[Any] = input_df.iloc[:, 0].tolist()
        labels_true: list[str] = label_df.iloc[:, 0].astype(str).tolist()

        if not corpus_values:
            raise ValueError("No corpus inputs provided.")

        input_queries = (
            self.data_spec.input_data
            if isinstance(self.data_spec.input_data, list)
            else [self.data_spec.input_data]
        )
        combined_query = " | ".join(q.value for q in input_queries)
        corpus_hash = self.data_store.get_data_fingerprint(sql_query=combined_query)

        if "predictions" in requested:
            pred_df = self._get_or_compute_predictions(corpus_values, corpus_hash)

            pred_labels = pred_df["pred_label"].astype(str).to_numpy()
            labels_true_arr = np.array(labels_true, dtype=str)
            kept_mask = pred_labels == labels_true_arr
            kept_idx = np.where(kept_mask)[0]

            logger.info(f"Correctly predicted inputs: {len(kept_idx)} / {len(corpus_values)}")

            if kept_idx.size == 0:
                raise ValueError("No correctly predicted inputs; cannot select seeds.")

            prob_vals = pred_df.loc[kept_idx, "prob"].astype(float).values
        else:
            kept_idx = np.arange(len(corpus_values), dtype=int)
            prob_vals = None

        dim_df: pd.DataFrame | None = None
        if "embeddings" in requested:
            assert self.embedder is not None, (
                "Embeddings requested but no embedding backend is configured."
            )
            embedder_id = self.embedder.model_id
            reduced_all = self._compute_reduced_embeddings(corpus_values, embedder_id, corpus_hash)
            reduced_kept = reduced_all[kept_idx]
            dim_cols = [f"dim_{i}" for i in range(reduced_kept.shape[1])]
            dim_df = pd.DataFrame(reduced_kept, columns=dim_cols)

        kept_values = [corpus_values[i] for i in kept_idx]
        kept_labels = [labels_true[i] for i in kept_idx]

        result_cols: dict[str, Any] = {}
        if "texts" in requested:
            result_cols["input"] = kept_values
            result_cols["label"] = kept_labels

        if "predictions" in requested and prob_vals is not None:
            result_cols["prob"] = prob_vals

        df = pd.DataFrame(result_cols)

        if dim_df is not None:
            dim_df = dim_df.reset_index(drop=True)
            df = pd.concat([dim_df, df.reset_index(drop=True)], axis=1)

        return df

    # ------------------------------------------------------------------
    # Helpers (used by strategies)
    # ------------------------------------------------------------------

    def _make_seed(self, value: Any, label: str, prob: float) -> FuzzingSeed:
        """Creates a FuzzingSeed wrapping ``value`` as an original ColumnarResource."""
        return FuzzingSeed(
            self._hist_len,
            initial_resource=ColumnarResource(value, original_resource=True),
            label=label,
            org_pred_prob=prob,
        )

    def _calculate_label_quotas(self, labels: list[str], total_target: int) -> dict[str, int]:
        """Splits ``total_target`` evenly across the unique labels."""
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
        """Reshapes seeds into full batches, padding to one batch or dropping leftovers."""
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

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_initial_seeds(
        self,
        nr_of_seeds_to_create: int,
        mutation_history_depth: int,
        batchsize_to_create: int,
    ) -> np.ndarray:
        """Creates the initial seed batches using the configured selection method.

        Args:
            nr_of_seeds_to_create (int): Total number of seeds to select.
            mutation_history_depth (int): History depth of each created seed.
            batchsize_to_create (int): Number of seeds per batch.

        Returns:
            np.ndarray: Seeds of shape ``(n_batches, batch_size)``.
        """
        self._nr = nr_of_seeds_to_create
        self._hist_len = mutation_history_depth
        self._batch_size = batchsize_to_create

        method_type = self.spec.method.type
        logger.info(f"Selecting seeds using method: {method_type}")

        strategy = registry.initial_seed_selection.create(self.spec.method)
        return strategy.select(self)
