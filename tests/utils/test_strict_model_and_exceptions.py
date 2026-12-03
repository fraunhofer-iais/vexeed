"""Tests for ``StrictSpec`` and the custom exception types."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from vexeed.utils.custom_exceptions import ConfigurationError, MutationException
from vexeed.utils.strict_model import StrictSpec


class ExampleSpec(StrictSpec):
    name: str
    size: int = 1


def test_strict_spec_rejects_unknown_fields():
    assert ExampleSpec(name="a").size == 1
    with pytest.raises(ValidationError):
        ExampleSpec(name="a", sise=2)  # typo must be reported


def test_strict_spec_json_schema_forbids_additional_properties():
    assert ExampleSpec.model_json_schema()["additionalProperties"] is False


def test_custom_exceptions_carry_information():
    exc = MutationException("failed", error_type="timeout")
    assert str(exc) == "failed"
    assert exc.error_type == "timeout"
    assert MutationException("x").error_type is None

    with pytest.raises(ConfigurationError, match="bad config"):
        raise ConfigurationError("bad config")
