"""Shared fixtures and test doubles for the vexeed test suite.

The tests in this suite run fully offline: no Docker, MLflow server, MinIO,
Postgres or LLM endpoint is required. Collaborators such as the MLflow logger
or the model under test are replaced by light-weight fakes defined here.
"""

from __future__ import annotations

import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from vexeed.core.seed import FuzzingSeed
from vexeed.interfaces.mutation import Mutation
from vexeed.strategies.resources.columnar import ColumnarResource
from vexeed.utils.custom_exceptions import MutationException

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class AppendMutation(Mutation):
    """Deterministic mutation that appends a suffix to a text resource."""

    def __init__(self, suffix: str = "!") -> None:
        super().__init__()
        self.suffix = suffix

    def __str__(self) -> str:
        return f"AppendMutation-{self.suffix}"

    def mutate(self, inp, random_seed, org_label=None):
        return ColumnarResource(inp.value + self.suffix, original_resource=False)


class FailingMutation(Mutation):
    """Mutation that always fails with a ``MutationException``."""

    def __str__(self) -> str:
        return "FailingMutation"

    def mutate(self, inp, random_seed, org_label=None):
        raise MutationException("boom", error_type="test_failure")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fixed_random_state():
    """Seeds the global RNGs (used e.g. by nlpaug) so every test is reproducible."""
    random.seed(0)
    np.random.seed(0)


@pytest.fixture(scope="session")
def registries():
    """Runs strategy discovery once so every strategy registry is populated."""
    import vexeed.registry as registry
    from vexeed.discovery import discover_all

    discover_all(raise_on_error=True)
    return registry


@pytest.fixture
def append_mutation() -> AppendMutation:
    return AppendMutation()


@pytest.fixture
def failing_mutation() -> FailingMutation:
    return FailingMutation()


@pytest.fixture
def make_resource():
    """Factory for original ``ColumnarResource`` objects."""

    def _make(value="a good movie", original=True) -> ColumnarResource:
        return ColumnarResource(value, original_resource=original)

    return _make


@pytest.fixture
def make_seed(make_resource):
    """Factory for ``FuzzingSeed`` objects wrapping an original text resource."""

    def _make(
        text: str = "a good movie",
        label: str = "positive",
        history_depth: int = 3,
        org_pred_prob: float | None = 0.9,
    ) -> FuzzingSeed:
        return FuzzingSeed(
            history_depth=history_depth,
            initial_resource=make_resource(text),
            label=label,
            org_pred_prob=org_pred_prob,
        )

    return _make


@pytest.fixture
def seed_batch(make_seed):
    """A ``(2, 2)`` object array of fresh seeds (2 batches of size 2)."""
    batch = np.empty((2, 2), dtype=object)
    texts = ["good movie", "bad movie", "great film", "awful film"]
    labels = ["positive", "negative", "positive", "negative"]
    for i, (t, lab) in enumerate(zip(texts, labels)):
        batch[i // 2, i % 2] = make_seed(t, lab)
    return batch


@pytest.fixture
def fake_mlflow_logger(tmp_path):
    """Stand-in for ``MLFlowLogger`` writing into a temporary directory."""
    logger = MagicMock()
    logger.output_path = str(tmp_path)
    logger.mutation_list = [AppendMutation(), FailingMutation()]
    return logger


@pytest.fixture
def fake_model():
    """Stand-in for the model under test (only metadata is accessed)."""
    return SimpleNamespace(_metadata=SimpleNamespace(hash="0" * 64, uuid="test-model"))
