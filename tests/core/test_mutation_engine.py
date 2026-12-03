"""Tests for the probability-based mutation engine in ``vexeed.core.mutation``."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from vexeed.core.mutation import IdentityBackupMutation, ProbBasedMutationEngine
from vexeed.utils.custom_exceptions import ConfigurationError


def _engine_spec(parallelize: bool, styles=("swap_word", "delete_word")):
    return ProbBasedMutationEngine.Spec.model_validate(
        {
            "style": "probability_based",
            "parallelize": parallelize,
            "mutations": [{"type": "rule", "style": s, "weight": 1} for s in styles],
        }
    )


def test_identity_backup_mutation_returns_input(make_resource):
    res = make_resource("same")
    backup = IdentityBackupMutation(reason="reversed")

    assert backup.mutate(res, random_seed=0) is res
    assert str(backup) == "IdentityBackupMutation-reversed"


def test_engine_builds_mutations_from_spec(registries):
    engine = ProbBasedMutationEngine(
        _engine_spec(parallelize=False),
        mlflow_logger=None,
        random_seed=0,
        genai_client=None,
    )
    assert len(engine.mutations) == 2
    assert engine.mut_weights == [1.0, 1.0]
    assert {str(m) for m in engine.mutations} == {
        "RuleBasedTextMutation-rule-swap_word",
        "RuleBasedTextMutation-rule-delete_word",
    }


def test_engine_without_mutations_raises(registries):
    spec = ProbBasedMutationEngine.Spec(style="probability_based", mutations=[])
    with pytest.raises(ConfigurationError):
        ProbBasedMutationEngine(spec, mlflow_logger=None, random_seed=0, genai_client=None)


def test_engine_spec_rejects_unknown_fields(registries):
    with pytest.raises(ValidationError):
        ProbBasedMutationEngine.Spec.model_validate(
            {"style": "probability_based", "mutations": [], "unknown_key": 1}
        )


@pytest.mark.parametrize("parallelize", [False, True])
def test_mutate_batch_returns_children_of_same_shape(registries, seed_batch, parallelize):
    engine = ProbBasedMutationEngine(
        _engine_spec(parallelize=parallelize),
        mlflow_logger=None,
        random_seed=42,
        genai_client=None,
    )
    new_batch = engine.mutate_batch(seed_batch)

    assert new_batch.shape == seed_batch.shape
    for ind, child in np.ndenumerate(new_batch):
        parent = seed_batch[ind]
        assert child is not parent
        assert child.label == parent.label
        assert child.origin_resource is parent.origin_resource
        assert child.last_applied_mutation is not None
        assert parent._mutation_count == 1
