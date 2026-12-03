"""Abstract base class shared by all MLflow-backed campaigns."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Literal

import mlflow
from pydantic import Field

from vexeed.store.base import DataStore
from vexeed.utils.env_reader import config
from vexeed.utils.logger import configure_logging
from vexeed.utils.mlflow_logger import MLFlowLogger
from vexeed.utils.strict_model import StrictSpec


class Experiment(ABC):
    """Abstract base for all MLflow-backed experiments.

    Concrete campaigns (fuzzing, best-of-n, registration, ...) subclass this
    to get consistent logging setup, MLflow tracking-server configuration,
    and a shared data store. Subclasses must implement ``run``.
    """

    # Default Docker image / user used when a subclass builds a model container.
    base_image: str = "python:3.10-slim-trixie"
    docker_user: str = "mlflow"
    # Name of the MLflow experiment; overridden by each concrete campaign.
    experiment_name: str = "Default"

    class LoggingSpec(StrictSpec):
        """Logging configuration for a run."""

        console_level: Literal["INFO", "ERROR", "WARNING", "DEBUG"] = Field(
            default="INFO", description="Console log level."
        )

    def __init__(self, logging_spec: Experiment.LoggingSpec) -> None:
        """Sets up logging, the data store, and the MLflow tracking connection.

        Args:
            logging_spec (Experiment.LoggingSpec): Logging configuration for this run.
        """
        super().__init__()

        configure_logging(**logging_spec.model_dump())
        self.logger = logging.getLogger(__name__)
        self.logger.info("Experiment Initiated")
        self._data_store = DataStore()

        # If no explicit tracking URI is configured, derive one from the
        # MLFLOW_HOST/MLFLOW_PORT env vars (falls back to MLflow's own default
        # if neither is set).
        if "MLFLOW_TRACKING_URI" not in config and "MLFLOW_HOST" in config:
            netloc = config["MLFLOW_HOST"]
            if "MLFLOW_PORT" in config:
                netloc += f":{config['MLFLOW_PORT']}"
            mlflow.set_tracking_uri(f"http://{netloc}")

        self.mlflow_logger = MLFlowLogger(
            trackMlflowSystemMetrics=False,
            experiment_name=self.experiment_name,
        )

    @abstractmethod
    def run(self, *args, **kwargs) -> None:
        """Runs the experiment. Must be implemented by every concrete campaign."""
