"""Tests for ``vexeed.utils.helper``."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from vexeed.utils import helper

HASH = "a" * 64


@pytest.mark.parametrize(
    "arg, expected", [(True, True), (False, False), ("true", True), ("FALSE", False)]
)
def test_get_bool(arg, expected):
    assert helper.get_bool(arg) is expected


def test_get_bool_rejects_garbage():
    with pytest.raises(AssertionError):
        helper.get_bool("yes")


def test_load_config_substitutes_environment_variables(tmp_path, monkeypatch):
    monkeypatch.setenv("VEXEED_TEST_SEED", "123")
    cfg_file = tmp_path / "cfg.yml"
    cfg_file.write_text("registration:\n  - seed: ${VEXEED_TEST_SEED}\n    name: x\n")

    assert helper.load_config(str(cfg_file)) == {"registration": [{"seed": 123, "name": "x"}]}


def test_find_and_replace_matching():
    cols = ["review", "review_title", "sentiment"]
    assert helper.find_matching(cols, "review.*") == ["review", "review_title"]
    assert helper.find_matching(cols, ["sent.*", "review$"]) == ["review", "sentiment"]
    assert helper.find_matching([], "x") == []
    assert helper.replace_matching(cols, {"review(.*)": r"text\1"}) == {
        "review": "text",
        "review_title": "text_title",
    }


def test_file_hash_and_spec_hash(tmp_path):
    f = tmp_path / "data.bin"
    f.write_bytes(b"vexeed")
    h = helper.get_file_hash(str(f))

    assert h == helper.get_file_hash(io.BytesIO(b"vexeed"))
    assert helper.is_sha256_hashval(h)
    assert helper.is_sha256_hashval("sha256:" + h)
    assert not helper.is_sha256_hashval("abc")
    assert not helper.is_sha256_hashval(None)

    assert helper.get_spec_hash({"a": 1}) == helper.get_spec_hash({"a": 1})
    assert helper.get_spec_hash({"a": 1}) != helper.get_spec_hash({"a": 2})


@pytest.mark.parametrize(
    "identifier, expected",
    [
        ("IMDB/LSTM", {"domain": "localhost", "name": "IMDB/LSTM", "tag": "latest"}),
        ("LSTM:v1", {"domain": "localhost", "name": "LSTM", "tag": "v1"}),
        (
            "example.com/IMDB/LSTM@sha256:" + HASH,
            {"domain": "example.com", "name": "IMDB/LSTM", "hash": HASH},
        ),
    ],
)
def test_identifier_to_uuid(monkeypatch, identifier, expected):
    monkeypatch.setitem(helper.config, "DOMAIN", "localhost")
    assert helper.identifier_to_uuid(identifier) == expected


def test_identifier_to_uuid_rejects_invalid_names():
    with pytest.raises(AssertionError):
        helper.identifier_to_uuid("not a valid name!")


def test_set_default_uuid():
    spec = helper.set_default_uuid({"name": "example.com/IMDB/LSTM:v2"})
    assert spec == {"name": "IMDB/LSTM", "domain": "example.com", "tag": "v2"}
    assert helper.full_name("m", "d", HASH) == f"d/m@sha256:{HASH}"


def test_domain_prefix_tag_validation():
    assert helper.is_valid_domain("example.com")
    assert not helper.is_valid_domain("example..com")
    assert helper.is_valid_prefix("a/b")
    assert not helper.is_valid_prefix("a//b")
    assert helper.is_valid_tag("v1.0")
    assert not helper.is_valid_tag("v 1")


def test_tokenizer_roundtrip_keeps_html_and_punctuation():
    text = "Great movie! <br /><br /> It's well-made."
    tokens = helper.custom_tokenizer(text)

    assert "<br />" in tokens
    assert "It's" in tokens
    assert "well-made" in tokens
    assert helper.custom_reverse_tokenizer(tokens) == text


def test_pyfunc_to_pa_table():
    table = helper.pyfunc_to_pa_table(["a", "b"])
    assert isinstance(table, pa.Table)
    assert table.column("value").to_pylist() == ["a", "b"]

    df_table = helper.pyfunc_to_pa_table(pd.DataFrame({"x": [1, 2]}))
    assert df_table.column("x").to_pylist() == [1, 2]

    arr_table = helper.pyfunc_to_pa_table(np.array([[1, 2], [3, 4]]))
    assert arr_table.num_rows == 2
