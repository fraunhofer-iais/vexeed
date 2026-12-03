"""Tests for ``KMultisectionCoverage`` (k-multisection and neuron boundary coverage).

Bound initialisation normally runs the model over a data-store query; here it is
replaced by fixed bounds so the bucketing logic can be tested in isolation.
"""

from __future__ import annotations

import numpy as np
import pytest

from vexeed.strategies.coverage.k_multisection import KMultisectionCoverage

K = 4
# One layer with 2 neurons, bounds [0, 1] for both
MAX_BOUNDS = [np.array([1.0, 1.0])]
MIN_BOUNDS = [np.array([0.0, 0.0])]


@pytest.fixture
def coverage(monkeypatch, fake_model):
    monkeypatch.setattr(
        KMultisectionCoverage,
        "_compute_upper_and_lower_bounds",
        staticmethod(lambda **_: (MAX_BOUNDS, MIN_BOUNDS)),
    )
    spec = KMultisectionCoverage.Spec.model_validate(
        {
            "style": "k_multisection",
            "coverage_type": "total",
            "k": K,
            "initialization_data": {"data": {"type": "sql", "value": 'SELECT "x" FROM "t"'}},
        }
    )
    return KMultisectionCoverage(
        spec, model=fake_model, data_store=None, pool_batch_size=2, random_seed=0
    )


@pytest.mark.parametrize(
    "val, expected_bucket",
    [
        (-0.5, 0),  # below lower bound -> lower boundary bucket
        (0.0, 1),
        (0.3, 2),
        (0.99, 4),
        (1.0, K),  # exactly the upper bound -> last regular bucket
        (1.5, K + 1),  # above upper bound -> upper boundary bucket
    ],
)
def test_get_bucket_index(val, expected_bucket):
    one_hot = KMultisectionCoverage._get_bucket_index(val, 1.0, 0.0, K)
    assert one_hot.shape == (K + 2,)
    assert one_hot.sum() == 1
    assert one_hot[expected_bucket]


def test_vectorised_buckets_match_scalar_version(coverage):
    coverage.max_bounds, coverage.min_bounds = MAX_BOUNDS, MIN_BOUNDS
    layer = np.array([[-0.5, 0.3], [1.0, 1.5]])

    buckets = coverage._compute_buckets_vectorized(layer, 0)

    assert buckets.shape == (2, 2, K + 2)
    for (i, j), val in np.ndenumerate(layer):
        expected = KMultisectionCoverage._get_bucket_index(val, 1.0, 0.0, K)
        np.testing.assert_array_equal(buckets[i, j], expected)


def test_total_and_boundary_coverage(coverage):
    # 4 seeds -> 2 batches. Neuron 0 hits buckets 1 and 2, neuron 1 hits bucket 4 and
    # the upper boundary.
    layer = np.array([[0.1, 0.9], [0.3, 0.9], [0.1, 1.2], [0.1, 0.9]])
    coverage.update_activations([layer], iteration_nr=0, model_prediction_parameters={})

    assert coverage.get_coverage(0, "total") == pytest.approx(3 / (2 * K))
    assert coverage.get_coverage(0, "neuronBoundaryTotal") == pytest.approx(1 / 4)
    np.testing.assert_allclose(coverage.get_coverage(0, "batch"), [3 / 8, 2 / 8])
    np.testing.assert_allclose(coverage.get_coverage(0, "neuronBoundaryBatch"), [0.0, 1 / 4])


def test_new_coverage_is_relative_to_previous_iterations(coverage):
    first = np.array([[0.1, 0.1], [0.1, 0.1], [0.1, 0.1], [0.1, 0.1]])
    second = np.array([[0.1, 0.1], [0.1, 0.1], [0.6, 0.1], [0.1, 0.1]])
    coverage.update_activations([first], iteration_nr=0, model_prediction_parameters={})
    coverage.update_activations([second], iteration_nr=1, model_prediction_parameters={})

    # Only batch 1 reaches a not-yet-covered bucket (neuron 0, bucket 3)
    np.testing.assert_allclose(coverage.get_coverage(1, "new"), [0.0, 1 / 8])
    assert coverage.get_coverage(1, "total") == pytest.approx(3 / 8)


def test_str(coverage):
    assert str(coverage) == f"kMultisectionCoverage_{K}"
