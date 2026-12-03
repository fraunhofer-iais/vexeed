"""Tests for ``LLMTextMutation`` using a fake GenAI client (no network access)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vexeed.strategies.mutation.llm_based import DEFAULT_LLM_PARAPHRASE_PROMPT, LLMTextMutation
from vexeed.strategies.resources.columnar import ColumnarResource
from vexeed.utils.custom_exceptions import MutationException

TEXT = "I loved this film. The ending was a bit too long though."


class FakeGenAIClient:
    """Returns a canned chat-completion response and records the request."""

    mutation_timeout = 5.0

    def __init__(self, content: str):
        self.content = content
        self.calls = []

    def chat_completion(self, **payload):
        self.calls.append(payload)
        return {"choices": [{"message": {"content": self.content}}]}


def _mutation(client, prompt=None) -> LLMTextMutation:
    spec = LLMTextMutation.Spec(
        type="LLM", style="paraphrase", weight=1, model="test-model", prompt=prompt
    )
    return LLMTextMutation(spec, mlflow_logger=None, genai_client=client)


def _tagged(original: str, mutated: str) -> str:
    return (
        f"<original_sentence>{original}</original_sentence>\n"
        f"<mutated_sentence>{mutated}</mutated_sentence>"
    )


def test_mutation_replaces_chosen_sentence():
    client = FakeGenAIClient(_tagged("I loved this film.", "I really enjoyed this movie."))
    result = _mutation(client).mutate(ColumnarResource(TEXT, True), random_seed=7)

    assert result.value == "I really enjoyed this movie. The ending was a bit too long though."
    assert result.original_resource is False

    payload = client.calls[0]
    assert payload["model"] == "test-model"
    assert payload["seed"] == 7
    assert payload["timeout"] == 5.0


def test_reconstruction_tolerates_whitespace_differences():
    client = FakeGenAIClient(
        _tagged("The ending   was a bit\ntoo long though.", "The ending dragged on.")
    )
    result = _mutation(client).mutate(ColumnarResource(TEXT, True), random_seed=1)
    assert result.value == "I loved this film. The ending dragged on."


def test_default_and_custom_prompts_embed_the_text():
    default = _mutation(FakeGenAIClient(""))
    assert default._prompt_template == DEFAULT_LLM_PARAPHRASE_PROMPT
    assert TEXT in default._build_llm_prompt(TEXT)

    custom = _mutation(FakeGenAIClient(""), prompt="Rewrite: {full_text}")
    assert custom._build_llm_prompt(TEXT).startswith(f"Rewrite: {TEXT}")


@pytest.mark.parametrize(
    "response, error_type",
    [
        (_tagged("I loved this film.", ""), "tag_extraction_failed"),
        (_tagged("I loved this film.", "I loved this film."), "unchanged_sentence"),
    ],
)
def test_invalid_llm_answers_raise_and_are_recorded(response, error_type):
    mutation = _mutation(FakeGenAIClient(response))

    with pytest.raises(MutationException):
        mutation.mutate(ColumnarResource(TEXT, True), random_seed=1)

    record = mutation.failed_mutation_records[-1]
    assert record["error_type"] == error_type
    assert record["text"] == TEXT


def test_api_timeout_is_classified():
    class TimeoutClient(FakeGenAIClient):
        def chat_completion(self, **payload):
            raise TimeoutError("request timed out")

    mutation = _mutation(TimeoutClient(""))
    with pytest.raises(MutationException):
        mutation.mutate(ColumnarResource(TEXT, True), random_seed=1)
    assert mutation.failed_mutation_records[-1]["error_type"] == "timeout"


def test_str_identifies_model_and_style():
    m = _mutation(SimpleNamespace(mutation_timeout=1))
    assert str(m) == "LLMTextMutation-LLM-test-model-paraphrase"
