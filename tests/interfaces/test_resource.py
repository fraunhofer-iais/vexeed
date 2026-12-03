"""Tests for the ``Resource`` interface and ``ColumnarResource``."""

from __future__ import annotations

import dataclasses
import io

import numpy as np
import pytest

from vexeed.interfaces.resource import Resource
from vexeed.strategies.resources.columnar import ColumnarResource


def test_resource_is_abstract():
    with pytest.raises(TypeError):
        Resource("x", original_resource=True)


def test_resource_is_immutable(make_resource):
    res = make_resource("text")
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.value = "other"


def test_offspring_counter_only_for_original_resources(make_resource):
    original = make_resource("orig", original=True)
    assert original.offspring_count == 0
    original.increase_offspring_count()
    original.increase_offspring_count()
    assert original.offspring_count == 2

    derived = make_resource("derived", original=False)
    with pytest.raises(ValueError):
        derived.increase_offspring_count()
    with pytest.raises(AttributeError):
        _ = derived.offspring_count


def test_to_model_input_single_value():
    assert ColumnarResource("hello", original_resource=True).to_model_input() == {"value": "hello"}
    assert ColumnarResource(["a", "b"], original_resource=True).to_model_input() == {
        "value": ["a", "b"]
    }


def test_to_model_input_multi_field():
    res = ColumnarResource({"caption": "a cat", "score": 3}, original_resource=True)
    assert res.to_model_input() == {"caption": "a cat", "score": 3}


@pytest.mark.parametrize("value", [None, "s", b"bytes", 1, 2.5, True])
def test_encode_for_transport_passes_primitives_through(value):
    assert Resource.encode_for_transport(value) == value


def test_encode_for_transport_numpy_roundtrip():
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    encoded = Resource.encode_for_transport(arr)

    assert isinstance(encoded, bytes)
    np.testing.assert_array_equal(np.load(io.BytesIO(encoded)), arr)


def test_encode_for_transport_nested_containers():
    arr = np.zeros(2)
    encoded = Resource.encode_for_transport({"imgs": (arr, arr), "txt": ["a"]})

    assert isinstance(encoded["imgs"], list)
    assert all(isinstance(e, bytes) for e in encoded["imgs"])
    assert encoded["txt"] == ["a"]


def test_encode_for_transport_rejects_unknown_types():
    with pytest.raises(TypeError):
        Resource.encode_for_transport(object())
