"""Spec field types that also accept unexpanded ``${VAR}`` placeholders."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

# Accepts either a real int, or an unexpanded ${VAR} placeholder string
# (useful for fields substituted at runtime via app.py::_expand_env_vars,
# but written before substitution has happened, e.g. in the JSON Schema
# used by editors for static YAML linting).
EnvInt = Annotated[
    int | str,
    Field(json_schema_extra={"pattern": r"^(-?\d+|\$\{[A-Z0-9_]+\})$"}),
]

EnvFloat = Annotated[
    float | str,
    Field(json_schema_extra={"pattern": r"^(-?\d+(\.\d+)?|\$\{[A-Z0-9_]+\})$"}),
]

EnvBool = Annotated[
    bool | str,
    Field(json_schema_extra={"pattern": r"^(true|false|\$\{[A-Z0-9_]+\})$"}),
]
