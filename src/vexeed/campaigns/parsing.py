"""Data parsing campaign — orchestrates artifact loading and registration."""

from __future__ import annotations

import logging
import traceback

import mlflow
from pydantic import Field

from vexeed.campaigns.base import Experiment
from vexeed.utils.data_artifacts import TableSet
from vexeed.utils.helper import full_name
from vexeed.utils.logger import upload_logs_to_mlflow
from vexeed.utils.strict_model import StrictSpec

logger = logging.getLogger(__name__)


class DataParsing(Experiment):
    """Parses and registers tabular data artifacts into the data store."""

    experiment_name = "DataParsing"

    class Spec(StrictSpec):
        """Campaign-level specification for data parsing (adds logging to artifact spec)."""

        logging: Experiment.LoggingSpec
        artifact: TableSet.Spec = Field(
            description="The tabular data artifact specification to parse and register."
        )

    def __init__(self, spec: DataParsing.Spec) -> None:
        """Stores the spec and logs the campaign configuration to MLflow.

        Args:
            spec (DataParsing.Spec): Validated campaign specification.
        """
        super().__init__(spec.logging)
        self._spec = spec
        self.mlflow_logger.store_configuration(spec)

    def run(self, debug: bool = False) -> None:
        """Loads the configured artifact and registers it in the data store.

        Args:
            debug: Unused for this campaign; kept for interface consistency
                with other campaigns' ``run`` signatures.
        """
        spec = self._spec
        run_success = False

        try:
            # Build and load the artifact from its spec (reads/parses the source data).
            data_artifact = TableSet(spec.artifact)
            data_artifact.load(spec.artifact)

            artname = data_artifact.uuid["name"]
            logger.info(f"Parsing of data artifact {artname}.")

            # Register the artifact; `add` returns False if an identical
            # artifact already exists in the store (dedup by content/uuid).
            if self._data_store.add(data_artifact):
                description = f"Data artifact '{artname}' has been added to the store."
                logger.info(description)
                logger.debug(f"Data artifact '{full_name(**data_artifact.uuid)}' added to store.")
                self.mlflow_logger.log_tag_to_mlflow(
                    "generated_data_artifact", full_name(**data_artifact.metadata.uuid)
                )
            else:
                description = f"Data artifact '{artname}' already in store."
                logger.info(description)
                logger.debug(f"Data artifact '{full_name(**data_artifact.uuid)}' already in store.")

            self.mlflow_logger.set_description(description=description)
            logger.info("Data parsing complete.")
            run_success = True

        except Exception as e:
            # Log the failure to both the local logger and MLflow, then
            # re-raise so the caller/CLI sees the failure.
            tb_str = traceback.format_exc()
            self.logger.error("Data parsing failed", exc_info=True)
            self.mlflow_logger.log_error_to_mlflow(e, tb_str)
            raise

        finally:
            # Always finalize MLflow logging and close out the run,
            # regardless of success or failure.
            self.mlflow_logger.finalize(success=run_success)
            upload_logs_to_mlflow()
            mlflow.end_run(status="FINISHED" if run_success else "FAILED")
