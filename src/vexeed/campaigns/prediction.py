"""Model prediction campaign.

Generates predictions for a set of specified inputs using a registered model.
Results are logged to MLflow and printed to console.
"""

from __future__ import annotations

import logging
import traceback
from tempfile import TemporaryDirectory

import mlflow
from pydantic import Field

from vexeed.campaigns.base import Experiment
from vexeed.infrastructure.model import Model
from vexeed.store.base import ModelStore, OCIStore
from vexeed.utils.logger import upload_logs_to_mlflow
from vexeed.utils.strict_model import StrictSpec

logger = logging.getLogger(__name__)


class ModelPrediction(Experiment):
    """Generates predictions for a set of specified inputs using a registered model."""

    experiment_name = "Prediction"

    class Spec(StrictSpec):
        """Top-level specification for running batch prediction."""

        model: Model.Spec
        logging: Experiment.LoggingSpec
        input: list[str] = Field(min_length=1, description="List of input texts to predict.")
        run_name: str | None = None

    def __init__(self, spec: ModelPrediction.Spec) -> None:
        """Initialises stores and the model handle for this campaign.

        Args:
            spec (ModelPrediction.Spec): Validated campaign specification.
        """
        super().__init__(spec.logging)
        self._spec = spec
        self._oci_store = OCIStore()
        self._model_store = ModelStore()
        self._model = Model(spec=spec.model)

    def run(self, debug: bool = False) -> None:
        """Generates predictions for the configured inputs using the registered model.

        Loads the model from the model store, sets it up in a temporary directory,
        runs inference, and logs results to MLflow.

        Args:
            debug: Flag to enable debug mode for the model container.
        """
        spec = self._spec
        self.mlflow_logger.log_spec(spec)

        run_success = False

        try:
            with TemporaryDirectory() as temp_dir:
                # ---------- MODEL SETUP ----------
                try:
                    uuid = self._model.uuid.copy()
                    name = uuid.pop("name")
                    model_md = self._model_store.load(name, temp_dir, **uuid)
                except RuntimeError as e:
                    logger.error(f"{self.__class__.__name__}.run() - Failed to load model: {e}")
                    raise

                self._model.metadata = model_md
                self._model.setup(temp_dir, debug)

                # ---------- PREDICTION ----------
                # Activations/logits are not needed for plain prediction; spec-level
                # prediction_parameters can still override these defaults.
                params = {
                    "return_activations": False,
                    "return_logits": False,
                    **spec.model.prediction_parameters,
                }

                logger.info(
                    f"Running prediction on {len(spec.input)} input(s) with params: {params}"
                )

                result = self._model.predict(data_input=spec.input, params=params)
                predictions = result["predictions"]

                # ---------- LOG RESULTS ----------
                for inp, pred in zip(spec.input, predictions):
                    logger.info(f"Input: {inp!r} → Prediction: {pred}")

                self.mlflow_logger.log_metric_to_mlflow(key="num_inputs", value=len(spec.input))
                self.mlflow_logger.set_description(
                    f"Prediction completed for {len(spec.input)} input(s)."
                )

            logger.info("Prediction experiment finished")
            run_success = True

        except Exception as e:
            # Log the failure to both the local logger and MLflow, then
            # re-raise so the caller/CLI sees the failure.
            tb_str = traceback.format_exc()
            logger.error("Prediction experiment failed", exc_info=True)
            self.mlflow_logger.log_error_to_mlflow(e, tb_str)
            raise

        finally:
            # Always finalize MLflow logging and close out the run,
            # regardless of success or failure.
            self.mlflow_logger.finalize(success=run_success)
            upload_logs_to_mlflow()
            mlflow.end_run(status="FINISHED" if run_success else "FAILED")
