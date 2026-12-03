"""Model registration campaign.

Builds a Docker image, trains the model in a container, evaluates it,
and stores the resulting model artifact in the model store.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
import traceback
from tempfile import TemporaryDirectory
from typing import Any

import mlflow
import pandas as pd
from pydantic import Field, model_validator

from vexeed.campaigns.base import Experiment
from vexeed.infrastructure.container import ContainerWrapper
from vexeed.infrastructure.model import Model
from vexeed.infrastructure.templates import DOCKERFILE, ML_MODEL
from vexeed.store.base import DataQuerySpec, DataSpec, ModelStore, OCIStore, pull_image
from vexeed.utils.env_types import EnvInt
from vexeed.utils.helper import full_name, get_file_hash, get_seed_from_time
from vexeed.utils.logger import upload_logs_to_mlflow
from vexeed.utils.strict_model import StrictSpec

logger = logging.getLogger(__name__)


class ModelRegistration(Experiment):
    """Builds a Docker image, trains the model in a container, and stores results."""

    experiment_name = "ModelRegistration"

    class Spec(StrictSpec):
        """Top-level specification for a model registration job."""

        model: Model.Spec = Field(description="The specification of the model to be registered.")
        base_image: str | None = Field(
            default=None,
            description="The docker base image. Defaults to python:3.10-slim-trixie.",
        )
        test_data: DataSpec | None = Field(
            default=None,
            description="Specification of input/labels used for evaluation (optional).",
        )
        train_data: DataSpec | None = Field(
            default=None,
            description="Specification of input/labels used for model training.",
        )
        validation_data: DataSpec | None = Field(
            default=None,
            description="Specification of input/labels used for model validation during training.",
        )
        additional_parameters: dict[str, Any] = Field(
            default_factory=dict,
            description="Additional parameters passed to the model registration function.",
        )
        seed: EnvInt = Field(default_factory=get_seed_from_time, description="Random seed.")
        logging: Experiment.LoggingSpec

        @model_validator(mode="after")
        def require_module_for_registration(self) -> ModelRegistration.Spec:
            """Ensures ``model.module`` is set."""
            if self.model.module is None:
                raise ValueError(
                    "'model.module' is required for the registration campaign "
                    "(it tells vexeed which Python file implements the model)."
                )
            return self

    def __init__(self, spec: ModelRegistration.Spec) -> None:
        """Initialises stores and the model handle for this campaign.

        Args:
            spec (ModelRegistration.Spec): Validated campaign specification.
        """
        super().__init__(spec.logging)
        self._spec = spec
        self._oci_store = OCIStore()
        self._model_store = ModelStore()
        self._model = Model(spec=spec.model)

        if spec.base_image is not None:
            self.base_image = spec.base_image

        self.mlflow_logger.store_configuration(spec)

    def _fetch_data(
        self, query_spec: DataQuerySpec | list[DataQuerySpec]
    ) -> tuple[pd.DataFrame, list]:
        """Fetch data from one or more queries and concatenate column-wise.

        Returns:
            df: Combined DataFrame of all query results.
            mds: List of metadata objects, one per query.

        Raises:
            ValueError: If multiple queries return different row counts.
        """
        specs = query_spec if isinstance(query_spec, list) else [query_spec]

        dfs, mds = [], []
        for q in specs:
            df, md = self._data_store.get_data(q)
            dfs.append(df)
            mds.append(md)

        if len(dfs) > 1:
            row_counts = [len(df) for df in dfs]
            if len(set(row_counts)) > 1:
                raise ValueError(
                    f"Row count mismatch across queries: {row_counts}. "
                    "All queries must return the same number of rows for safe column alignment."
                )
            return pd.concat(dfs, axis=1), mds

        return dfs[0], mds

    def run(self, debug: bool = False) -> None:
        """Builds/reuses a container image, trains the model inside it, and stores results.

        Fetches configured train/validation/test datasets, builds (or reuses a
        cached) Docker image containing the model and task scripts, runs the
        in-container ``/register`` task, then persists the resulting model
        artifact and container image, logging metrics/metadata to MLflow.

        Args:
            debug: Flag to enable debug mode for the model container.
        """
        spec = self._spec
        run_success = False
        description = ""

        try:
            self.mlflow_logger.log_spec(spec)

            # check that model tasks (registration, predict, ...) exist
            task_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "tasks",
            )
            if not os.path.isdir(task_dir) or not os.listdir(task_dir):
                raise RuntimeError("Failed to find model tasks.")

            # ---------- DATA ----------
            # Fetch each configured dataset split (train/validation/test) from
            # the data store and assemble them into the shape expected by the
            # in-container registration task: {"input": {...}, "labels": {...}}.
            datasets = {}
            for dataset_name in ["train_data", "validation_data", "test_data"]:
                dataset_spec: DataSpec | None = getattr(spec, dataset_name, None)
                if dataset_spec is None:
                    continue

                # Fetch input data (one or multiple queries)
                input_df, input_mds = self._fetch_data(dataset_spec.input_data)
                datasets[dataset_name] = {
                    "input": {col: input_df[col].to_numpy() for col in input_df.columns},
                }

                # Fetch label data if provided
                if dataset_spec.label_data is not None:
                    label_df, _ = self._fetch_data(dataset_spec.label_data)
                    if len(input_df) != len(label_df):
                        raise ValueError(
                            f"Row count mismatch for '{dataset_name}': "
                            f"input has {len(input_df)} rows, labels have {len(label_df)} rows."
                        )
                    datasets[dataset_name]["labels"] = {
                        col: label_df[col].to_numpy() for col in label_df.columns
                    }

                # Log artifact metadata for each input query
                for i, md in enumerate(input_mds):
                    self.mlflow_logger.log_param_to_mlflow(
                        f"{dataset_name}_input_artifact_{i}", md[0]
                    )

            with TemporaryDirectory() as temp_dir:
                code_dir = os.path.join(temp_dir, "code")
                data_dir = os.path.join(temp_dir, "data")
                os.mkdir(data_dir)

                logger.debug("Copying task modules from %s to %s", task_dir, code_dir)
                # copy all task modules to code directory
                shutil.copytree(task_dir, code_dir)
                self._model.copy_sources_to(code_dir)
                logger.debug("Model sources copied into %s", code_dir)

                # create an MLmodel file in MLflow python_function format:
                mlmodel_path = os.path.join(temp_dir, "MLmodel")
                with open(mlmodel_path, "w", encoding="utf8") as f:
                    f.write(ML_MODEL.format(docker_user=self.docker_user))
                logger.debug("Base MLmodel file written to %s", mlmodel_path)

                # Pull base image
                logger.info("Pulling base Docker image %s", self.base_image)
                digest = pull_image(self.base_image)
                logger.info("Using base image digest %s", digest)

                # Build Dockerfile
                requirements = self._model.externals
                if requirements:
                    requirements = "RUN pip install " + " ".join(requirements)

                buildfile = os.path.join(temp_dir, "Dockerfile")
                with open(buildfile, "w", encoding="utf8") as f:
                    f.write(
                        DOCKERFILE.format(
                            base_image=f"{digest}",
                            user=self.docker_user,
                            python_reqs=requirements,
                        )
                    )

                # Check for cached image based on the Dockerfile content hash,
                # so identical environments are not rebuilt from scratch.
                filehash = get_file_hash(buildfile)
                image_md = self._oci_store.find_image(filehash)
                if image_md is not None:
                    logger.info("Reusing previously built container image %s", image_md.full_name)
                    self._oci_store.load(**image_md.uuid)
                else:
                    logger.info("No cached image found; a new container image will be built.")

                # Create container wrapper (builds the image if not cached, and
                # starts the container running the "register" task script).
                wrapper = ContainerWrapper(
                    temp_dir,
                    task="register",
                    image_md=image_md,
                    debug=debug,
                )

                self._model.image_uuid = wrapper.image.uuid if image_md is None else image_md.uuid
                with open(mlmodel_path, "a", encoding="utf8") as fh:
                    uuid = self._model.image_uuid
                    image_name = full_name(
                        name=uuid["name"], domain=uuid["domain"], hash=uuid["hash"]
                    )
                    fh.write(f"    docker_image: {image_name}\n")
                self.mlflow_logger.log_param_to_mlflow("registration_docker_image", image_name)

                # Run registration in container: trains/evaluates the model and
                # returns metrics plus the path to the produced artifacts.
                evaluation_results, artifacts_path = wrapper.register(
                    additional_parameters=spec.additional_parameters,
                    datasets=datasets if datasets else None,
                )

                if evaluation_results is not None:
                    for key in evaluation_results:
                        self.mlflow_logger.log_metric_to_mlflow(
                            key=key, value=evaluation_results[key]
                        )
                else:
                    logger.warning(
                        "No evaluation results returned from container; "
                        "proceeding to store model without metrics."
                    )

                # Always collect artifacts — sets model_md.uri required by ModelStore.add()
                self._model.collect_results(temp_dir, artifacts_path)
                logger.info("Collected results into model object")

                # Store container image (always, regardless of evaluation results)
                if image_md is None:
                    logger.info(
                        "No cached container image found. "
                        "Now storing the newly built Docker image in the OCI store. "
                        "This streams and compresses the entire image tarball and "
                        "can take a while for large images..."
                    )
                    start_time = time.perf_counter()
                    self._oci_store.add(wrapper.image, buildfile_hash=filehash)
                    elapsed = time.perf_counter() - start_time
                    logger.info(
                        "Finished storing new container image in OCI store (%.1f seconds).",
                        elapsed,
                    )
                else:
                    logger.info("Reusing previously built container image %s", image_md.full_name)
                    self._oci_store.load(**image_md.uuid)

                name = self._model.metadata.name
                description = f"Successfully registered model **{name}**."

                # Add model to store (always, regardless of evaluation results)
                if self._model_store.add(self._model):
                    logger.info("Model '%s' added to model store", name)
                else:
                    logger.info("Model '%s' already exists in model store; not added again", name)
                    description += " Model was already in store."

                self.mlflow_logger.log_tag_to_mlflow(
                    "generated_model", full_name(**self._model.metadata.uuid)
                )
                self.mlflow_logger.set_description(description)

            logger.info("Model registration experiment finished and logged to MLflow")
            run_success = True

        except Exception as e:
            # Log the failure to both the local logger and MLflow, then
            # re-raise so the caller/CLI sees the failure.
            tb_str = traceback.format_exc()
            self.logger.error("Registration failed", exc_info=True)
            self.mlflow_logger.log_error_to_mlflow(e, tb_str)
            raise

        finally:
            # Always finalize MLflow logging and close out the run,
            # regardless of success or failure.
            self.mlflow_logger.finalize(success=run_success)
            upload_logs_to_mlflow()
            mlflow.end_run(status="FINISHED" if run_success else "FAILED")
