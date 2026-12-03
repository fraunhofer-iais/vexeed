"""Tests for ``NeuronActivationCoverage``."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vexeed.strategies.coverage.neuron_activation import NeuronActivationCoverage


def _coverage(pool_batch_size=2, threshold=0.5) -> NeuronActivationCoverage:
    spec = NeuronActivationCoverage.Spec(
        style="neuron_activation", coverage_type="total", coverage_threshold=threshold
    )
    return NeuronActivationCoverage(
        spec, model=None, data_store=None, pool_batch_size=pool_batch_size, random_seed=0
    )


# 4 seeds (2 batches of 2), one layer with 4 neurons
FIRST = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
)
SECOND = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
)


def test_first_update_counts_only_current_activations():
    cov = _coverage()
    cov.update_activations([FIRST], iteration_nr=0)

    assert cov.get_coverage(0, "total") == pytest.approx(2 / 4)
    np.testing.assert_allclose(cov.get_coverage(0, "batch"), [1 / 4, 1 / 4])
    np.testing.assert_allclose(cov.get_coverage(0, "new"), [1 / 4, 1 / 4])


def test_second_update_accumulates_total_and_reports_new():
    cov = _coverage()
    cov.update_activations([FIRST], iteration_nr=0)
    cov.update_activations([SECOND], iteration_nr=1)

    # neurons 0, 1 (previous) and 2 (new) are covered
    assert cov.get_coverage(1, "total") == pytest.approx(3 / 4)
    # batch 0 activates a new neuron (2); batch 1 only re-activates neuron 0
    np.testing.assert_allclose(cov.get_coverage(1, "new"), [1 / 4, 0.0])


def test_accepts_torch_tensors():
    cov = _coverage()
    cov.update_activations([torch.tensor(FIRST)], iteration_nr=0)
    assert isinstance(cov.inp_act[0], np.ndarray)
    assert cov.get_coverage(0, "total") == pytest.approx(0.5)


def test_stale_iteration_and_unknown_type_raise():
    cov = _coverage()
    cov.update_activations([FIRST], iteration_nr=0)
    with pytest.raises(AssertionError):
        cov.get_coverage(1, "total")
    with pytest.raises(ValueError):
        cov.get_coverage(0, "unknown")


def test_alias_registration():
    cov = _coverage()
    cov.add_ff_alias(alias="ffCoverage", cov_type="new")
    assert cov.ff_alias == {"new": "ffCoverage"}
