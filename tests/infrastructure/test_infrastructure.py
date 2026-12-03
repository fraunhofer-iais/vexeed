"""Tests for infrastructure helpers that do not require Docker or network access."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from vexeed.infrastructure import torch_index
from vexeed.infrastructure.container import ContainerWrapper
from vexeed.infrastructure.genai_client import GenAIClient

# ---------------------------------------------------------------------------
# PyTorch wheel index selection
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_torch(monkeypatch):
    """Pretends a given PyTorch build is installed in the app environment."""
    import torch

    def _install(version: str, cuda: str | None):
        monkeypatch.setattr(torch, "__version__", version)
        monkeypatch.setattr(torch.version, "cuda", cuda)
        torch_index.installed_torch.cache_clear()

    yield _install
    torch_index.installed_torch.cache_clear()


@pytest.mark.parametrize(
    "version, cuda, expected",
    [
        ("2.14.1+cu126", "12.6", ("2.14.1", "cu126")),
        ("2.14.1+cu130", "13.0", ("2.14.1", "cu130")),
        ("2.14.1+cpu", None, ("2.14.1", "cpu")),
        ("2.14.1", "12.8", ("2.14.1", "cu128")),  # plain PyPI CUDA wheel
        ("2.14.1", None, ("2.14.1", "cpu")),  # plain PyPI CPU wheel (e.g. macOS)
    ],
)
def test_model_containers_follow_the_app_torch_build(
    fake_torch, monkeypatch, version, cuda, expected
):
    monkeypatch.setenv("FUZZ_GPU", "auto")
    fake_torch(version, cuda)

    assert torch_index.installed_torch() == expected
    assert torch_index.resolve_torch_index() == expected[1]
    assert torch_index.torch_build_args() == {
        "torch_index_url": f"https://download.pytorch.org/whl/{expected[1]}",
        "torch_version": expected[0],
    }


def test_gpu_can_be_disabled(fake_torch, monkeypatch):
    fake_torch("2.14.1+cu126", "12.6")
    monkeypatch.setenv("FUZZ_GPU", "off")

    assert torch_index.resolve_torch_index() == "cpu"
    assert torch_index.torch_build_args()["torch_index_url"].endswith("/cpu")


# ---------------------------------------------------------------------------
# Model-container input normalisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data, expected",
    [
        (["a", "b"], [{"value": "a"}, {"value": "b"}]),
        ([{"value": "a"}, {"img": b"x", "cap": "c"}], [{"value": "a"}, {"img": b"x", "cap": "c"}]),
        ({"text": ["a", "b"]}, [{"text": "a"}, {"text": "b"}]),
        (pd.DataFrame({0: ["a"]}), [{"0": "a"}]),
        ("single", [{"value": "single"}]),
    ],
)
def test_normalize_rows(data, expected):
    assert ContainerWrapper._normalize_rows(data) == expected


# ---------------------------------------------------------------------------
# GenAI client singleton
# ---------------------------------------------------------------------------


@pytest.fixture
def genai_reset():
    GenAIClient.reset()
    yield
    GenAIClient.reset()


def test_genai_client_requires_api_key(genai_reset, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    with pytest.raises(ValueError):
        GenAIClient(GenAIClient.Spec(base_url="http://localhost:1"))
    assert not GenAIClient.is_initialized()
    with pytest.raises(RuntimeError):
        GenAIClient.get()


@pytest.mark.parametrize("kwargs", [{}, {"base_url": ""}], ids=["missing", "empty"])
def test_genai_client_spec_requires_base_url(kwargs):
    with pytest.raises(ValidationError):
        GenAIClient.Spec(**kwargs)


def test_genai_client_uses_configured_base_url(genai_reset, monkeypatch):
    # The SDK's own fallback must not apply: only the spec decides the endpoint.
    monkeypatch.setenv("OPENAI_BASE_URL", "http://ignored.invalid/v1")
    client = GenAIClient(GenAIClient.Spec(base_url="http://localhost:1/v1"), api_key="dummy-key")

    assert str(client._client.base_url).rstrip("/") == "http://localhost:1/v1"


def test_genai_client_is_a_singleton(genai_reset):
    spec = GenAIClient.Spec(base_url="http://localhost:1", mutation_timeout=3)
    first = GenAIClient(spec, api_key="dummy-key")
    second = GenAIClient()

    assert first is second
    assert GenAIClient.get() is first
    assert first.mutation_timeout == 3
