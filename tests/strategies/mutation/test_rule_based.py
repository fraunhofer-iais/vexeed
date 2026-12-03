"""Tests for ``RuleBasedTextMutation`` (nlpaug-backed text perturbations)."""

from __future__ import annotations

import pytest

from vexeed.strategies.mutation.rule_based import RuleBasedTextMutation
from vexeed.strategies.resources.columnar import ColumnarResource
from vexeed.utils.custom_exceptions import MutationException
from vexeed.utils.helper import custom_tokenizer

TEXT = "The movie was surprisingly good and the actors were great ."
STYLES = ["change_char", "swap_char", "swap_word", "delete_word"]


def _mutation(style: str) -> RuleBasedTextMutation:
    return RuleBasedTextMutation(RuleBasedTextMutation.Spec(type="rule", style=style))


@pytest.mark.parametrize("style", STYLES)
def test_mutation_returns_new_non_original_resource(style):
    original = ColumnarResource(TEXT, original_resource=True)
    mutated = _mutation(style).mutate(original, random_seed=1)

    assert isinstance(mutated, ColumnarResource)
    assert mutated.original_resource is False
    assert isinstance(mutated.value, str)
    assert mutated.value != TEXT
    # The input resource is never modified
    assert original.value == TEXT


def test_delete_word_removes_one_token():
    mutated = _mutation("delete_word").mutate(ColumnarResource(TEXT, True), random_seed=1)
    assert len(custom_tokenizer(mutated.value)) == len(custom_tokenizer(TEXT)) - 1


def test_html_tags_are_preserved():
    text = "A <br /> fine film <br /> with style"
    for _ in range(5):
        mutated = _mutation("swap_word").mutate(ColumnarResource(text, True), random_seed=1)
        assert mutated.value.count("<br />") == 2


def test_str_contains_type_and_style():
    assert str(_mutation("swap_word")) == "RuleBasedTextMutation-rule-swap_word"


def test_unknown_style_raises():
    with pytest.raises(KeyError):
        _mutation("does_not_exist")


def test_failure_is_wrapped_and_recorded(monkeypatch):
    mutation = _mutation("swap_word")

    def broken(_):
        raise RuntimeError("nlpaug broke")

    monkeypatch.setattr(mutation, "_mutation_func", broken)

    with pytest.raises(MutationException):
        mutation.mutate(ColumnarResource(TEXT, True), random_seed=3)

    assert mutation.number_of_failed_mutations == 1
    record = mutation.failed_mutation_records[0]
    assert record["error_type"] == "RuntimeError"
    assert record["original_text"] == TEXT
    assert record["random_seed"] == 3
