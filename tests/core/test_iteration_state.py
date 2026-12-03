"""Tests for the ``FuzzingIterationState`` state machine."""

from __future__ import annotations

import numpy as np
import pytest

from vexeed.core.iteration_state import FuzzingIterationState


@pytest.fixture
def state(fake_mlflow_logger):
    return FuzzingIterationState(
        FuzzingIterationState.Spec(),
        coverage_model={},
        pool=None,
        mlflow_logger=fake_mlflow_logger,
        model_prediction_parameters={"batch_size": 8},
    )


def test_iteration_number_can_only_be_initialised_once(state):
    state.initialize_iteration_number(-2)
    assert state.current_iteration_number == -2
    assert state.pre_loop is True

    with pytest.raises(ValueError):
        state.initialize_iteration_number(-1)


def test_positive_initial_iteration_number_is_rejected(state):
    with pytest.raises(AssertionError):
        state.initialize_iteration_number(1)


def test_batch_requires_iteration_number_first(state, seed_batch):
    with pytest.raises(AssertionError):
        state.initialize_batch(seed_batch, np.array([0, 1]))


def test_initialize_batch_and_accessors(state, seed_batch):
    state.initialize_iteration_number(-1)
    state.initialize_batch(seed_batch, np.array([0, 1]))

    assert state.get_batch() is seed_batch
    np.testing.assert_array_equal(state.get_batch_pool_indices(), [0, 1])
    with pytest.raises(ValueError):
        state.initialize_batch(seed_batch, np.array([0, 1]))


def test_advance_leaves_pre_loop_at_zero(state, seed_batch, fake_mlflow_logger):
    state.initialize_iteration_number(-1)
    state.initialize_batch(seed_batch, np.array([0, 1]))

    state.advance_iteration_number()

    assert state.current_iteration_number == 0
    assert state.pre_loop is False
    fake_mlflow_logger.store_time_value.assert_called_once()


def test_batch_as_model_input_is_flat_and_includes_params(state, seed_batch):
    state.initialize_iteration_number(0)
    state.initialize_batch(seed_batch, np.array([0, 1]))

    rows, params = state.get_batch_as_model_input()

    assert rows == [
        {"value": "good movie"},
        {"value": "bad movie"},
        {"value": "great film"},
        {"value": "awful film"},
    ]
    assert params == {"return_activations": True, "batch_size": 8}
