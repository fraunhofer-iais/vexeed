"""Tests for the disk-backed ``CacheManager``."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from vexeed.utils.cache_manager import CacheManager


@pytest.fixture
def cache(tmp_path) -> CacheManager:
    return CacheManager(root_dir=str(tmp_path / "cache"), default_quota=None)


@pytest.mark.parametrize(
    "payload, fmt",
    [
        (pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), "parquet"),
        (np.arange(5), "npz"),
        ({"upper_0": np.ones(3), "lower_0": np.zeros(3)}, "npz"),
        ({"list": [1, 2, 3], "name": "x"}, "json"),
        ({1, 2, 3}, "pkl"),
    ],
)
def test_save_and_load_roundtrip_with_format_detection(cache, payload, fmt):
    meta = {"dataset": "test", "version": 1}
    key = cache.make_key("ns", meta)
    cache.save(key, payload, meta)

    assert os.path.exists(os.path.join(cache.root_dir, "ns", key.key, f"data.{fmt}"))
    loaded = cache.load(key, meta)

    if isinstance(payload, pd.DataFrame):
        pd.testing.assert_frame_equal(loaded, payload)
    elif isinstance(payload, np.ndarray):
        # a single array is stored under the "arr" key of the npz archive
        np.testing.assert_array_equal(loaded["arr"], payload)
    elif isinstance(payload, dict) and fmt == "npz":
        for k, v in payload.items():
            np.testing.assert_array_equal(loaded[k], v)
    else:
        assert loaded == payload


def test_make_key_is_stable_and_meta_sensitive(cache):
    assert cache.make_key("ns", {"a": 1, "b": 2}) == cache.make_key("ns", {"b": 2, "a": 1})
    assert cache.make_key("ns", {"a": 1}) != cache.make_key("ns", {"a": 2})


def test_load_returns_none_for_missing_or_mismatching_meta(cache):
    meta = {"v": 1}
    key = cache.make_key("ns", meta)
    assert cache.load(key, meta) is None

    cache.save(key, [1, 2], meta)
    assert cache.is_valid(key, meta)
    assert not cache.is_valid(key, {"v": 2})
    assert cache.load(key, {"v": 2}) is None


def test_invalidate_removes_bundle(cache):
    meta = {"v": 1}
    key = cache.make_key("ns", meta)
    cache.save(key, [1], meta)
    cache.invalidate(key)
    assert not cache.exists(key)


def test_quota_prunes_old_bundles_but_keeps_pinned(tmp_path):
    cache = CacheManager(root_dir=str(tmp_path / "c"), default_quota=2)
    keys = []
    for i in range(4):
        meta = {"i": i}
        key = cache.make_key("ns", meta)
        cache.save(key, [i], meta)
        if i == 0:
            cache.pin(key)
        keys.append(key)

    remaining = [k for k in keys if cache.exists(k)]
    assert len(remaining) <= 3  # quota + pinned bundle
    assert cache.exists(keys[0])  # pinned bundle survives pruning
    assert cache.exists(keys[-1])  # most recent bundle is protected
