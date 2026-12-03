"""Tests for the built-in termination criteria."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from vexeed.strategies.termination.iteration_count import IterationCountTermination
from vexeed.strategies.termination.over_mutation import OverMutationTermination
from vexeed.strategies.termination.pool_diversity import PoolDiversityTermination
from vexeed.strategies.termination.runtime_duration import RuntimeDurationTermination


def _state(iteration: int):
    return SimpleNamespace(current_iteration_number=iteration)


def test_iteration_count_termination():
    crit = IterationCountTermination(
        IterationCountTermination.Spec(style="iteration_count_termination", max_iterations=3),
        seedpool=None,
    )
    assert not crit.check_termination(_state(0))
    assert not crit.check_termination(_state(2))
    assert crit.check_termination(_state(3))


def test_iteration_count_spec_requires_positive_limit():
    with pytest.raises(ValidationError):
        IterationCountTermination.Spec(style="iteration_count_termination", max_iterations=0)


def test_runtime_duration_termination(monkeypatch):
    import vexeed.strategies.termination.runtime_duration as module

    now = [1000.0]
    monkeypatch.setattr(module.time, "time", lambda: now[0])
    crit = RuntimeDurationTermination(
        RuntimeDurationTermination.Spec(style="runtime_duration_termination", max_runtime_min=2),
        seedpool=None,
    )

    now[0] += 119
    assert not crit.check_termination(_state(0))
    now[0] += 1
    assert crit.check_termination(_state(0))


def test_pool_diversity_termination():
    pool = SimpleNamespace(get_diversity_count=lambda: pool.count, count=5)
    crit = PoolDiversityTermination(
        PoolDiversityTermination.Spec(
            style="pool_diversity_termination", min_original_seeds_in_pool=3
        ),
        seedpool=pool,
    )
    assert not crit.check_termination(_state(0))
    pool.count = 3
    assert not crit.check_termination(_state(0))
    pool.count = 2
    assert crit.check_termination(_state(0))


def test_over_mutation_termination_propagates_limit_to_pool():
    pool = SimpleNamespace(
        max_mutations_per_seed=None,
        overmutated=False,
        all_seeds_overmutated=lambda: pool.overmutated,
    )
    crit = OverMutationTermination(
        OverMutationTermination.Spec(style="over_mutation_termination", max_mutations_per_seed=4),
        seedpool=pool,
    )

    assert pool.max_mutations_per_seed == 4
    assert not crit.check_termination(_state(0))
    pool.overmutated = True
    assert crit.check_termination(_state(0))
