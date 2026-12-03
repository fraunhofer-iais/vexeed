"""Merged configuration from the ``.env`` file and the process environment."""

from __future__ import annotations

import os

from dotenv import dotenv_values

config: dict = {
    **dotenv_values(".env"),
    **os.environ,
}
