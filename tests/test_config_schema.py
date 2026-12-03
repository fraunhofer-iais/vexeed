"""End-to-end validation of the shipped campaign configurations and JSON schema export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vexeed.schema_export import CampaignFile, export_schema
from vexeed.utils.helper import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIG_FILES = sorted(CONFIG_DIR.glob("*.yml"))
SECTIONS = ("prediction", "bestOfN", "fuzzing", "registration", "parsing")


@pytest.fixture
def campaign_env(monkeypatch):
    """Environment variables referenced via ``${...}`` in the example configs."""
    monkeypatch.setenv("SEED", "42")
    monkeypatch.setenv("USERNAME", "example-user")


def test_example_configs_exist():
    assert CONFIG_FILES, f"no campaign configs found in {CONFIG_DIR}"


@pytest.mark.parametrize("config_file", CONFIG_FILES, ids=lambda p: p.name)
def test_example_configs_validate(registries, campaign_env, config_file):
    campaign = CampaignFile.model_validate(load_config(str(config_file)))

    assert any(getattr(campaign, s) for s in SECTIONS), f"{config_file.name} defines no campaign"


def test_examples_cover_every_campaign_type(registries, campaign_env):
    covered = {
        s
        for f in CONFIG_FILES
        for s in SECTIONS
        if getattr(CampaignFile.model_validate(load_config(str(f))), s)
    }
    assert covered == set(SECTIONS)


def test_invalid_config_is_rejected(registries, campaign_env):
    cfg = load_config(str(CONFIG_DIR / "IMDB_Distilbert.yml"))
    cfg["fuzzing"][0]["oracle"] = {"style": "does_not_exist"}

    with pytest.raises(Exception):
        CampaignFile.model_validate(cfg)


def test_export_schema_writes_json_schema(registries, tmp_path):
    out = tmp_path / "schema.json"
    export_schema(str(out))

    schema = json.loads(out.read_text())
    assert schema["additionalProperties"] is False
    assert set(SECTIONS) <= set(schema["properties"])
