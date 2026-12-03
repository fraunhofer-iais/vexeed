"""Tests for the columnar seed population builder and initial seed selection strategies.

The data-store/model access of ``SeedPopulationBuilder.fetch_data`` is replaced by
an in-memory DataFrame of already-predicted corpus rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from vexeed.core.seed import FuzzingSeed
from vexeed.strategies.seed_initializer.columnar import SeedPopulationBuilder

CORPUS = pd.DataFrame(
    {
        "input": [f"text {i}" for i in range(12)],
        "label": ["positive"] * 8 + ["negative"] * 4,
        "prob": [0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.5, 0.52, 0.99],
    }
)


class InMemoryBuilder(SeedPopulationBuilder):
    """Builder that serves ``CORPUS`` instead of querying store and model."""

    def __init__(self, method, random_seed: int = 0):
        self.spec = SeedPopulationBuilder.Spec.model_validate(
            {"modality": "columnar", "random_seed": random_seed, "method": method}
        )
        self.rng = np.random.default_rng(random_seed)

    def fetch_data(self, requested):
        return CORPUS.copy()


def _all_seeds(batches):
    return [s for _, s in np.ndenumerate(batches)]


@pytest.mark.parametrize(
    "method",
    [
        {"type": "random", "balance_labels": False},
        {"type": "random", "balance_labels": True},
        {"type": "strong_seeds"},
        {"type": "weak_seeds"},
    ],
)
def test_create_initial_seeds_shape_and_content(registries, method):
    builder = InMemoryBuilder(method)
    batches = builder.create_initial_seeds(
        nr_of_seeds_to_create=8, mutation_history_depth=3, batchsize_to_create=4
    )

    assert batches.shape == (2, 4)
    seeds = _all_seeds(batches)
    assert all(isinstance(s, FuzzingSeed) for s in seeds)
    assert all(s.current_resource.original_resource for s in seeds)
    assert all(s.current_resource.value in set(CORPUS["input"]) for s in seeds)
    assert len({s.current_resource.value for s in seeds}) == 8


def test_balanced_random_selection_respects_label_quotas(registries):
    builder = InMemoryBuilder({"type": "random", "balance_labels": True})
    batches = builder.create_initial_seeds(8, 1, 4)

    labels = [s.label for s in _all_seeds(batches)]
    assert labels.count("positive") == 4
    assert labels.count("negative") == 4


def test_strong_seeds_pick_most_confident_inputs(registries):
    builder = InMemoryBuilder({"type": "strong_seeds"})
    batches = builder.create_initial_seeds(4, 1, 4)

    probs = sorted(s.org_pred_prob for s in _all_seeds(batches))
    assert probs == sorted(CORPUS["prob"].nlargest(4).tolist())


def test_selection_is_reproducible_for_same_seed(registries):
    def values(seed):
        b = InMemoryBuilder({"type": "random"}, random_seed=seed).create_initial_seeds(4, 1, 2)
        return [s.current_resource.value for s in _all_seeds(b)]

    assert values(5) == values(5)


def test_method_string_shorthand_and_embedding_requirement(registries):
    spec = SeedPopulationBuilder.Spec.model_validate(
        {"modality": "columnar", "random_seed": 1, "method": "strong_seeds"}
    )
    assert spec.method.type == "strong_seeds"

    # Cluster-based selection needs embedding + dimensionality-reduction config
    with pytest.raises(ValidationError):
        SeedPopulationBuilder.Spec.model_validate(
            {"modality": "columnar", "random_seed": 1, "method": {"type": "diverse_cluster"}}
        )


def test_label_quotas_distribute_remainder():
    builder = InMemoryBuilder({"type": "random"})
    quotas = builder._calculate_label_quotas(["a", "b", "c", "a"], total_target=10)
    assert sum(quotas.values()) == 10
    assert sorted(quotas.values()) == [3, 3, 4]
    assert builder._calculate_label_quotas([], 5) == {}


def test_reshape_batches_drops_leftovers_and_pads_small_inputs():
    builder = InMemoryBuilder({"type": "random"})
    builder._batch_size = 3

    assert builder._reshape_batches(np.arange(7, dtype=object)).shape == (2, 3)

    with pytest.warns(UserWarning):
        padded = builder._reshape_batches(np.array([1, 2], dtype=object))
    assert padded.tolist() == [[1, 2, 2]]
