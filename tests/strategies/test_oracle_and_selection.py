"""Tests for the metamorphic oracle and the fitness-based seed selection strategy."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vexeed.strategies.oracle.metamorphic import MetamorphicOracle
from vexeed.strategies.seed_selection.fitness_based import FitnessBasedSeedSelectionStrategy


class DummySeed:
    """Minimal seed exposing only what the oracle reads."""

    def __init__(self, label, cur_prediction):
        self.label = label
        self.cur_prediction = cur_prediction


def test_metamorphic_oracle_flags_changed_predictions():
    batch = np.empty((2, 2), dtype=object)
    batch[0, 0] = DummySeed("positive", "positive")
    batch[0, 1] = DummySeed("positive", "negative")
    batch[1, 0] = DummySeed("negative", "negative")
    batch[1, 1] = DummySeed("negative", "positive")

    scores = MetamorphicOracle().check_oracle(batch)

    assert scores.shape == (2, 2)
    np.testing.assert_array_equal(scores.astype(int), [[0, 1], [0, 1]])


def _selection(n: int) -> FitnessBasedSeedSelectionStrategy:
    return FitnessBasedSeedSelectionStrategy(
        FitnessBasedSeedSelectionStrategy.Spec(style="fitness_based", nr_batches_per_it=n)
    )


def _fake_pool(probabilities):
    rows = len(probabilities)
    pool = np.arange(rows * 2, dtype=object).reshape(rows, 2)
    return SimpleNamespace(pool=pool, fitness_probabilities=np.asarray(probabilities))


def test_selection_returns_distinct_rows_and_their_indices():
    np.random.seed(0)
    pool = _fake_pool([0.25, 0.25, 0.25, 0.25])
    batches, indices = _selection(3).choose_batches_from_pool(pool)

    assert batches.shape == (3, 2)
    assert len(set(indices.tolist())) == 3
    np.testing.assert_array_equal(batches, pool.pool[indices])
    # A copy is returned, so modifying it does not touch the pool
    batches[0, 0] = "changed"
    assert "changed" not in pool.pool


def test_selection_never_picks_zero_probability_slots():
    np.random.seed(1)
    pool = _fake_pool([0.5, 0.0, 0.5, 0.0])
    for _ in range(20):
        _, indices = _selection(2).choose_batches_from_pool(pool)
        assert sorted(indices.tolist()) == [0, 2]


def test_selection_fails_if_not_enough_selectable_batches():
    with pytest.raises(ValueError):
        _selection(3).choose_batches_from_pool(_fake_pool([1.0, 0.0, 0.0]))
