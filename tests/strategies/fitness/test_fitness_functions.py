"""Tests for the built-in fitness functions."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from vexeed.strategies.fitness.constant import FitnessFunctionConstant
from vexeed.strategies.fitness.coverage import FitnessFunctionCoverage


def _state(pool_indices, writeback=None):
    return SimpleNamespace(
        get_batch_pool_indices=lambda: np.asarray(pool_indices),
        get_batch_pool_writeback_indices=lambda: np.asarray(writeback),
    )


# ---------------------------------------------------------------------------
# Constant fitness
# ---------------------------------------------------------------------------


def test_constant_fitness_pre_loop_initialisation():
    ff = FitnessFunctionConstant()
    info = np.full((4, ff.nr_of_information), np.nan)
    backups = np.full(4, np.nan)

    info = ff.get_initial_batch_information_pre_loop(info, _state([0, 2]))
    backups = ff.get_fitness_backups_pre_loop(info, backups, _state([0, 2]))
    values = ff.calculate_fitness_function_val(info)

    np.testing.assert_array_equal(values[[0, 2]], [1.0, 1.0])
    assert np.isnan(values[[1, 3]]).all()
    np.testing.assert_array_equal(backups[[0, 2]], [1.0, 1.0])


def test_constant_fitness_backups_for_new_batches():
    ff = FitnessFunctionConstant()
    backups = ff.get_fitness_backups_for_new_mutated_batches(
        old_batch_info=np.ones((3, 1)),
        fitness_values=np.ones(3),
        old_backups=np.full(3, np.nan),
        iteration_state=_state([0], writeback=[1]),
    )
    assert backups[1] == 1.0
    assert np.isnan(backups[[0, 2]]).all()


# ---------------------------------------------------------------------------
# Coverage fitness
# ---------------------------------------------------------------------------


def test_coverage_fitness_spec_requires_weight_for_inherit():
    with pytest.raises(ValidationError):
        FitnessFunctionCoverage.Spec(
            style="coverage", nr_last_batch_for_scaling=4, new_batches_ff_strategy="inherit"
        )
    spec = FitnessFunctionCoverage.Spec(
        style="coverage",
        nr_last_batch_for_scaling=4,
        new_batches_ff_strategy="inherit",
        inheritance_weight=0.5,
    )
    assert spec.inheritance_weight == 0.5


def test_coverage_fitness_values_are_positive_and_nan_for_missing_info():
    ff = FitnessFunctionCoverage(
        FitnessFunctionCoverage.Spec(
            style="coverage", nr_last_batch_for_scaling=4, new_batches_ff_strategy="mean"
        )
    )
    assert ff.nr_of_information == 2

    # columns: scaled coverage, steps since last update
    info = np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 2.0], [np.nan, np.nan]])
    values = ff.calculate_fitness_function_val(info)

    assert values.shape == (4,)
    assert np.all(values[:3] > 0)  # weakest batch is floored above zero
    assert values[2] >= values[1] >= values[0]
    assert np.isnan(values[3])
