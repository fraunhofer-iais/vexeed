"""Tests for ``vexeed.core.pool.SeedPool``.

The seed population builder (which normally queries the data store and the
model container) is replaced by a fake returning pre-built seeds, so the pool
logic itself can be exercised offline.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from vexeed.core.iteration_state import FuzzingIterationState
from vexeed.core.pool import SeedPool
from vexeed.strategies.fitness.constant import FitnessFunctionConstant

POOL_BATCH_SIZE = 2


def _pool_spec(**overrides) -> SeedPool.Spec:
    cfg = {
        "data_spec": {
            "input_data": {"type": "sql", "value": 'SELECT "text" FROM "DS"."table"'},
            "label_data": {"type": "sql", "value": 'SELECT "label" FROM "DS"."table"'},
        },
        "seed_initialization": {
            "modality": "columnar",
            "random_seed": 1,
            "method": {"type": "random", "balance_labels": False},
        },
        "initial_pool_size": 4,
        "pool_batch_size": POOL_BATCH_SIZE,
        "max_pool_size": 8,
        "history_depth": 2,
        "nr_considered_for_removal": 4,
    }
    cfg.update(overrides)
    return SeedPool.Spec.model_validate(cfg)


@pytest.fixture
def pool(registries, monkeypatch, seed_batch, fake_mlflow_logger):
    fake_builder = SimpleNamespace(create_initial_seeds=lambda **_: seed_batch)
    monkeypatch.setattr(registries.seed_population_builder, "create", lambda *a, **k: fake_builder)
    return SeedPool(
        _pool_spec(),
        fitness_function=FitnessFunctionConstant(),
        model=None,
        data_store=None,
        random_seed=0,
        mlflow_logger=fake_mlflow_logger,
        model_prediction_parameters={},
    )


def _iteration_state(pool, mlflow_logger):
    return FuzzingIterationState(
        FuzzingIterationState.Spec(),
        coverage_model={},
        pool=pool,
        mlflow_logger=mlflow_logger,
        model_prediction_parameters={},
    )


# ---------------------------------------------------------------------------
# Spec validation
# ---------------------------------------------------------------------------


def test_spec_accepts_valid_configuration(registries):
    spec = _pool_spec()
    assert spec.initial_pool_size == 4
    assert spec.seed_initialization.modality == "columnar"


@pytest.mark.parametrize(
    "overrides",
    [
        {"initial_pool_size": 5},  # not divisible by batch size
        {"max_pool_size": 2},  # smaller than initial pool
        {"nr_considered_for_removal": 10},  # more than available batches
        {"pool_batch_size": 0},
    ],
)
def test_spec_rejects_inconsistent_sizes(registries, overrides):
    with pytest.raises(ValidationError):
        _pool_spec(**overrides)


# ---------------------------------------------------------------------------
# Pool behaviour
# ---------------------------------------------------------------------------


def test_pool_is_filled_with_initial_seeds(pool, seed_batch, fake_mlflow_logger):
    assert pool.pool.shape == (4, POOL_BATCH_SIZE)
    assert pool.pool[0, 0] is seed_batch[0, 0]
    assert pool.pool[2, 0] is None  # remaining slots empty

    # Every initial seed gets a lineage number and a pre-loop location
    assert pool.pool[0, 0].display_id.endswith("@-1-0-0")
    assert pool.get_diversity_count() == 4
    assert len(pool.original_resources_and_labels) == 4

    seedpool_dir = os.path.join(fake_mlflow_logger.output_path, "seedpool")
    assert os.path.exists(os.path.join(seedpool_dir, "seeds_registry.csv"))
    assert os.path.exists(os.path.join(seedpool_dir, "pool_snapshots.csv"))


def test_pre_loop_update_sets_fitness_probabilities(pool, seed_batch, fake_mlflow_logger):
    state = _iteration_state(pool, fake_mlflow_logger)
    state.initialize_iteration_number(-1)
    state.initialize_batch(seed_batch, np.array([0, 1]))

    pool.update_batch_from_iteration_state(state)

    np.testing.assert_allclose(pool.fitness_probabilities, [0.5, 0.5, 0.0, 0.0])


def test_add_to_pool_fills_empty_slots_first(pool, seed_batch, append_mutation, fake_mlflow_logger):
    state = _iteration_state(pool, fake_mlflow_logger)
    state.initialize_iteration_number(-1)
    state.initialize_batch(seed_batch, np.array([0, 1]))
    pool.update_batch_from_iteration_state(state)

    mutated = np.empty_like(seed_batch)
    for ind, seed in np.ndenumerate(seed_batch):
        mutated[ind] = seed.mutate(append_mutation, random_seed=0)
    state._current_batch = mutated
    state._state_flags["defected_seeds_replaced"] = True

    inserted = pool.add_to_pool(state)

    assert sorted(inserted.tolist()) == [2, 3]
    assert pool.pool[2, 0].current_resource.value.endswith("!")
    # Original seeds are kept, so diversity is unchanged
    assert pool.get_diversity_count() == 4
    assert np.isclose(pool.fitness_probabilities.sum(), 1.0)


def test_all_seeds_overmutated(pool, append_mutation):
    assert pool.all_seeds_overmutated() is False  # no limit configured

    pool.max_mutations_per_seed = 0
    assert pool.all_seeds_overmutated() is False  # nobody mutated yet

    for slot, pos, seed in list(pool._iter_pool_seeds()):
        pool.pool[slot, pos] = seed.mutate(append_mutation, random_seed=0)
    assert pool.all_seeds_overmutated() is True


def test_get_backup_value_returns_fresh_original_seed(pool):
    pool.fitness_vals = np.array([1.0, 1.0, 1.0, 1.0])
    seed, fitness = pool.get_backup_value()

    originals = [res for res, _ in pool.original_resources_and_labels]
    assert any(seed.current_resource is res for res in originals)
    assert seed.last_applied_mutation is None
    assert fitness == 1.0
