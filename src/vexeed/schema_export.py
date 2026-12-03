"""JSON Schema export for campaign YAML files."""

from __future__ import annotations

import json
from pathlib import Path

from vexeed.campaigns.best_of_n import ModelBestOfNJailbreaking
from vexeed.campaigns.fuzzing import ModelFuzzing
from vexeed.campaigns.parsing import DataParsing
from vexeed.campaigns.prediction import ModelPrediction
from vexeed.campaigns.registration import ModelRegistration
from vexeed.utils.strict_model import StrictSpec


class CampaignFile(StrictSpec):
    """Schema for a full vexeed campaign YAML file (e.g. configs/IMDB_*.yml)."""

    prediction: list[ModelPrediction.Spec] | None = None
    bestOfN: list[ModelBestOfNJailbreaking.Spec] | None = None
    fuzzing: list[ModelFuzzing.Spec] | None = None
    registration: list[ModelRegistration.Spec] | None = None
    parsing: list[DataParsing.Spec] | None = None


def export_schema(path: str = "cache/vexeed-config.schema.json") -> None:
    """Dumps a JSON Schema for editor-side YAML validation/autocomplete.

    Must run *after* discovery, because `SpecUnion.__get_pydantic_core_schema__`
    (registry.py) builds each tagged union lazily from whatever is currently
    registered in `mutation`, `coverage`, `oracle`, etc.
    """
    from vexeed.discovery import discover_all

    discover_all()  # populate all registries first!

    schema = CampaignFile.model_json_schema()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(schema, indent=2))
