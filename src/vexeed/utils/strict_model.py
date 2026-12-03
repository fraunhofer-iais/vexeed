"""Strict pydantic base model shared by all Specs."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class StrictSpec(BaseModel):
    """Base for all campaign/strategy Specs: rejects unknown fields.

    Required so JSON-Schema exports set `additionalProperties: false`,
    which is what makes typo'd keys show up as errors in editors.
    """

    model_config = ConfigDict(extra="forbid")
