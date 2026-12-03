"""Tests for ``vexeed.core.seed.FuzzingSeed``."""

from __future__ import annotations

import pytest

from vexeed.core.mutation import IdentityBackupMutation


def test_initial_state(make_seed):
    seed = make_seed("hello world", "positive", history_depth=2)

    assert seed.label == "positive"
    assert seed.org_pred_prob == 0.9
    assert seed.current_resource.value == "hello world"
    assert seed.origin_resource is seed.current_resource
    assert seed.previous_resource is None
    assert seed.last_applied_mutation is None
    assert seed.cur_prediction is None
    # Not inserted into a pool yet -> no display id
    assert seed.display_id is None


def test_mutate_creates_child_and_keeps_parent_unchanged(make_seed, append_mutation):
    parent = make_seed("hello")
    child = parent.mutate(append_mutation, random_seed=1)

    assert child is not parent
    assert child.current_resource.value == "hello!"
    assert child.previous_resource.value == "hello"
    assert child.last_applied_mutation is append_mutation
    assert child.label == parent.label

    # Parent is untouched apart from its mutation counter
    assert parent.current_resource.value == "hello"
    assert parent.last_applied_mutation is None
    assert parent._mutation_count == 1
    assert child._mutation_count == 0


def test_mutate_tracks_offspring_and_mutation_type_counts(make_seed, append_mutation):
    seed = make_seed("x")
    child = seed.mutate(append_mutation, random_seed=1)
    grandchild = child.mutate(append_mutation, random_seed=2)

    assert grandchild.current_resource.value == "x!!"
    assert grandchild._mutation_type_count == {str(append_mutation): 2}
    # The shared original resource counts every offspring of the lineage
    assert seed.origin_resource.offspring_count == 2
    assert grandchild.origin_resource is seed.origin_resource


def test_failed_mutation_falls_back_to_identity_backup(make_seed, failing_mutation):
    seed = make_seed("unchanged")
    child = seed.mutate(failing_mutation, random_seed=1)

    assert child.current_resource.value == "unchanged"
    assert isinstance(child.last_applied_mutation, IdentityBackupMutation)
    assert str(child.last_applied_mutation) == "IdentityBackupMutation-direct_failure"
    assert child._mutation_type_count == {"IdentityBackupMutation-direct_failure": 1}


def test_mutate_indirectly_with_and_without_result(make_seed, append_mutation, make_resource):
    seed = make_seed("abc")

    ok = seed.mutate_indirectly(append_mutation, make_resource("abc?", original=False))
    assert ok.current_resource.value == "abc?"
    assert ok.last_applied_mutation is append_mutation

    failed = seed.mutate_indirectly(append_mutation, None)
    assert failed.current_resource.value == "abc"
    assert isinstance(failed.last_applied_mutation, IdentityBackupMutation)
    assert seed._mutation_count == 2


def test_history_is_bounded(make_seed, append_mutation):
    seed = make_seed("s", history_depth=2)
    for i in range(5):
        seed = seed.mutate(append_mutation, random_seed=i)

    # history_depth + 1 resources are retained, newest first
    assert seed.get_resource_from_history(0).value == "s!!!!!"
    assert seed.get_resource_from_history(1).value == "s!!!!"
    assert seed.get_resource_from_history(2).value == "s!!!"
    with pytest.raises(IndexError):
        seed.get_resource_from_history(3)
    with pytest.raises(IndexError):
        seed.get_mutation_from_history(2)


def test_update_prediction_shifts_previous(make_seed):
    seed = make_seed()
    seed.update_prediction("positive", 0.8)
    seed.update_prediction("negative", 0.6)

    assert seed.cur_prediction == "negative"
    assert seed.cur_pred_prob == 0.6
    assert seed.previous_prediction == "positive"
    assert seed.previous_pred_prob == 0.8


def test_display_id_and_parent_id(make_seed, append_mutation):
    seed = make_seed()
    seed._origin_number = 7
    seed._creation_location = (-1, 3, 1)
    assert seed.display_id == "7@-1-3-1"

    child = seed.mutate(append_mutation, random_seed=0)
    assert child.parent_display_id == "7@-1-3-1"
    assert child.origin_number == 7
    # Child is not placed in the pool yet
    assert child.creation_location is None
    assert child.display_id is None
