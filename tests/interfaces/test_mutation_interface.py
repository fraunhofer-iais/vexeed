"""Tests for the ``Mutation`` base class bookkeeping."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from vexeed.interfaces.mutation import Mutation, TextMutation
from vexeed.strategies.mutation.rule_based import RuleBasedTextMutation


def test_mutation_is_abstract():
    with pytest.raises(TypeError):
        Mutation()
    with pytest.raises(TypeError):
        TextMutation()


def test_failed_mutations_are_recorded_in_memory_without_logger(append_mutation):
    append_mutation.register_failed_mutation({"reason": "x"})

    assert append_mutation.number_of_failed_mutations == 1
    record = append_mutation.failed_mutation_records[0]
    assert record["mutation"] == str(append_mutation)
    assert record["reason"] == "x"
    # Missing classification gets a defensive default
    assert record["error_type"] == "unknown"


def test_failed_mutations_are_forwarded_to_logger():
    logger = MagicMock()
    spec = RuleBasedTextMutation.Spec(type="rule", style="swap_word", weight=2)
    mutation = RuleBasedTextMutation(spec, mlflow_logger=logger)

    mutation.register_failed_mutation({"error_type": "timeout"})

    logger.store_mutation_error.assert_called_once()
    record = logger.store_mutation_error.call_args.args[0]
    assert record["error_type"] == "timeout"
    # The full mutation configuration is attached for traceability
    assert record["mutation_settings"] == {"type": "rule", "style": "swap_word", "weight": 2.0}
    assert mutation.failed_mutation_records == []
