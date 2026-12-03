"""MLflow logging of fuzzing run parameters, metrics and artifacts."""

from __future__ import annotations

import csv
import json
import os
import pstats
import re
import shutil
from collections.abc import MutableMapping
from cProfile import Profile
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

import mlflow
import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel

if TYPE_CHECKING:
    from vexeed.interfaces.mutation import Mutation


class MLFlowLogger:
    """Logs results to MLflow."""

    def __init__(
        self,
        trackMlflowSystemMetrics: bool,
        run_name: str | None = None,
        experiment_name: str = "Default",
    ) -> None:
        """Initialises the MLFlowLogger and starts an MLflow run.

        Args:
            trackMlflowSystemMetrics (bool): Whether to enable MLflow system metrics logging.
            run_name (Optional[str]): The name for the MLflow run. Defaults to None.
            experiment_name (str): The name of the MLflow experiment to log to.
                Defaults to ``"Default"``.

        Raises:
            RuntimeError: If the output directories and files cannot be created.
        """
        # Temporary dir
        output_path = os.path.join(
            os.path.split(os.path.dirname(os.path.abspath(__file__)))[0], "temp_out"
        )
        # Check if there is an out directory else create it, then initialize it
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        self.output_path = output_path

        self._mutation_list: list[Mutation] | None = None

        # Create the mlflow
        if trackMlflowSystemMetrics:
            mlflow.enable_system_metrics_logging()
        else:
            mlflow.disable_system_metrics_logging()
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            exp_id = mlflow.create_experiment(experiment_name)
        else:
            exp_id = experiment.experiment_id

        mlflow.start_run(experiment_id=exp_id)

        # Use system metrics logging
        mlflow.enable_system_metrics_logging()
        try:
            self._create_dirs_and_initialize_files()
        except Exception as e:
            raise RuntimeError(f"Could not create the files for logging the results: {e}")

    def set_description(self, description: str) -> None:
        """Sets the description of the current MLflow run.

        Args:
            description (str): Description text for the MLflow run.

        Raises:
            RuntimeError: If there is no active MLflow run.
        """
        run = mlflow.active_run()
        if run is None:
            raise RuntimeError("There needs to exist an active MLflow run to set the description.")
        else:
            mlflow.MlflowClient().set_tag(run.info.run_id, "mlflow.note.content", description)

    @property
    def mutation_list(self):
        """The mutation list.

        Setting the mutation list will automatically initialize the corresponding files.
        """
        return self._mutation_list

    @mutation_list.setter
    def mutation_list(self, mutation_list: list[Mutation]) -> None:
        self._mutation_list = mutation_list

    def log_metric_to_mlflow(self, key: str, value: float, step: int | None = None):
        """Logs a metric to MLflow.

        Args:
            key (str): The metric key.
            value (float): The metric value.
            step (Optional[int]): The step associated with the metric. Defaults to None.
        """
        mlflow.log_metric(key=key, value=value, step=step)

    def log_param_to_mlflow(self, key: str, value: str):
        """Logs a parameter to MLflow.

        Args:
            key (str): The parameter key to log.
            value (str): The parameter value to log.
        """
        mlflow.log_param(key, value)

    def log_tag_to_mlflow(self, key: str, value: str):
        """Logs a tag to MLflow.

        Args:
            key (str): The tag key to log.
            value (str): The tag value to log.
        """
        mlflow.set_tag(key=key, value=value)

    def log_spec(self, spec: BaseModel) -> None:
        """Logs the spec config as parameters to MLflow.

        Args:
            spec (StrictSpec): The campaign configuration spec (e.g. ``ModelFuzzing.Spec``)
                to log.
        """
        # Log the whole spec to mlflow
        loggable_spec = MLFlowLogger._flatten_spec_for_readable_logging(spec)
        mlflow.log_params(loggable_spec)

    def log_error_to_mlflow(self, error: Exception, traceback_str: str = "") -> None:
        """Logs an error to MLflow.

        Stores a short error summary as MLflow tags and writes full error details
        (including the traceback) to a local artifact file.

        Args:
            error (Exception): The exception that occurred.
            traceback_str (str): The traceback string. Defaults to ``""``.
        """
        error_msg = str(error)[:500]
        mlflow.set_tag("error_message", error_msg)
        mlflow.set_tag("error_type", type(error).__name__)

        # Log full error details as an artifact
        error_file_path = os.path.join(self.output_path, "runtime_error_log.txt")
        with open(error_file_path, "w", encoding="utf-8") as f:
            f.write(f"Error Type: {type(error).__name__}\n\n")
            f.write(traceback_str)

    def store_coverage_value(
        self,
        iteration_nr: int,
        coverage_value: float | np.ndarray,
        coverage_desc: str,
    ) -> None:
        """Stores the current coverage value to the CSV file and logs it to MLflow.

        Args:
            iteration_nr (int): The iteration the coverage value corresponds to.
            coverage_value (Union[float, np.ndarray]): The coverage value or array of
                values in case of new or batch coverage.
                Shape: scalar or (numberBatches,), dtype: float.
            coverage_desc (str): The description of the coverage.
        """
        with open(os.path.join(self.output_path, "coverage", "coverage.csv"), "a") as f:
            cov_value = re.sub(r"\s+", " ", str(coverage_value)).strip()
            f.write(f"{iteration_nr};{cov_value};{coverage_desc}\n")
        # Check if the value can also be tracked using mlflow metrics
        if isinstance(coverage_value, float):
            mlflow.log_metric(key=coverage_desc, value=coverage_value, step=iteration_nr)

    def store_time_value(self, time: str, event: str) -> None:
        """Stores a timestamp to the times CSV file.

        Args:
            time (str): The timestamp (generated by ``time.time()``).
            event (str): The event the timestamp corresponds to.
        """
        with open(os.path.join(self.output_path, "time", "times.csv"), "a") as f:
            f.write(f"{time};{event}\n")

    def store_mutation_error(self, error_data: dict) -> None:
        """Appends one full-detail mutation-failure record to the mutation error log.

        Each record is written as a single JSON object per line (JSON Lines
        format) to ``mutation_errors/mutation_errors.json`` and later uploaded to
        MLflow as an artifact. Unlike CSV, this never truncates or escapes long
        free-text fields (the mutation's full configured settings, the complete
        original text, the complete LLM prompt/raw response, the exact sentences
        an LLM mutation echoed back, ...), so the precise cause of every mutation
        failure stays fully traceable.

        Args:
            error_data (dict): The failure record, typically produced by
                ``Mutation.register_failed_mutation``.
        """
        file_path = os.path.join(self.output_path, "mutation_errors", "mutation_errors.json")
        with open(file_path, "a", encoding="utf-8") as log_file:
            json.dump(error_data, log_file, ensure_ascii=False, default=str)
            log_file.write("\n")

    def store_input_space_coverage(
        self, iteration_nr: int, nr_seeds_sent: int, method: str, coverage: float
    ) -> None:
        """Stores the input space measure value to the CSV file and logs it to MLflow.

        Args:
            iteration_nr (int): The iteration the value corresponds to.
            nr_seeds_sent (int): The total number of seeds sent to the model up to this
                iteration.
            method (str): The method used to calculate the coverage.
            coverage (float): The input space measure value.
        """
        with open(
            os.path.join(self.output_path, "input_space_coverage", "input_space_coverage.csv"), "a"
        ) as f:
            f.write(f"{iteration_nr};{nr_seeds_sent};{method};{coverage}\n")
        # Also log to mlflow current run
        mlflow.log_metric(key=f"input_space_cov_{method}", value=coverage, step=iteration_nr)

    def store_seeds_sent_to_model(
        self,
        iteration_sent: int,
        seeds_sent: np.ndarray,
    ) -> None:
        """Stores the seeds sent to the model in the corresponding CSV file.

        Args:
            iteration_sent (int): The iteration number.
            seeds_sent (np.ndarray): The seeds sent to the model in this iteration
                (the current batch). Shape: (numberBatches, poolBatchSize), dtype: object.
        """
        with open(
            os.path.join(self.output_path, "input_space_coverage", "seeds_sent_to_model.csv"),
            "a",
            newline="",
        ) as f:
            writer = csv.writer(f, delimiter=";")
            for seed in seeds_sent.flatten():
                writer.writerow([iteration_sent, seed.cur_pred_prob, seed.current_resource.value])

    def store_configuration(self, spec: BaseModel) -> None:
        """Creates a ``.yml`` file containing the spec in the output directory.

        Args:
            spec (StrictSpec): The specification to be stored.
        """
        dump = spec.model_dump(mode="json")
        with open(os.path.join(self.output_path, "configuration", "config.yml"), "w") as file:
            yaml.dump(dump, file)

    def store_seedpool_fitness_probs(
        self,
        fitness_probs: np.ndarray,
        changed_seedpool_indices: None | np.ndarray = None,
        selected_seedpool_indices: None | np.ndarray = None,
    ) -> None:
        """Stores the current fitness probabilities from the seed pool to a file.

        Args:
            fitness_probs (np.ndarray): The fitness probabilities.
                Shape: (maxPoolsize,), dtype: float.
            changed_seedpool_indices (Union[None, np.ndarray]): Indices where
                batches were changed before the new fitness values were calculated.
                Defaults to None. Shape: (numberBatches,), dtype: int.
            selected_seedpool_indices (Union[None, np.ndarray]): Indices that were
                selected. Defaults to None. Shape: (numberBatches,), dtype: int.

        Raises:
            AssertionError: If both ``changed_seedpool_indices`` and
                ``selected_seedpool_indices`` are provided simultaneously.
        """
        assert (changed_seedpool_indices is None) or (selected_seedpool_indices is None), (
            "One of the indices arguments must be none."
        )

        n_slots = len(fitness_probs)
        slot_cols = ";".join(f"slot_{i}" for i in range(n_slots))
        file_path = os.path.join(self.output_path, "seedpool", "fitness_probs.csv")
        write_header = not os.path.exists(file_path) or os.path.getsize(file_path) == 0

        def _fmt(v: float) -> str:
            return "NaN" if np.isnan(v) else f"{v:.6f}"

        with open(file_path, "a", newline="") as f:
            if write_header:
                f.write(f"row_type;{slot_cols}\n")

            if selected_seedpool_indices is not None:
                ind_arr = np.full_like(fitness_probs, np.nan)
                ind_arr[selected_seedpool_indices] = -0.5
                f.write("selected_marker;" + ";".join(_fmt(v) for v in ind_arr) + "\n")

            if changed_seedpool_indices is not None:
                ind_arr = np.full_like(fitness_probs, np.nan)
                ind_arr[changed_seedpool_indices] = -1.0
                f.write("changed_marker;" + ";".join(_fmt(v) for v in ind_arr) + "\n")

            f.write("fitness_probs;" + ";".join(_fmt(v) for v in fitness_probs) + "\n")

    def _create_dirs_and_initialize_files(self) -> None:
        """Creates a new directory at ``output_path`` containing relevant subdirectories.

        If the directory already exists, its contents are removed before recreation.
        """
        # First check if the dir exists and if it does remove its contents
        if os.path.exists(self.output_path):
            # Remove the directory and all its contents
            shutil.rmtree(self.output_path)
        # Create the directory
        os.makedirs(self.output_path)

        # Create subfolders inside the main folder
        # times
        subfolder_path = os.path.join(self.output_path, "time")
        os.makedirs(subfolder_path)
        with open(os.path.join(subfolder_path, "times.csv"), "w") as f:
            # Write the specified line to the file
            f.write("Timestamp;Action\n")

        # mutation errors (renamed from the former "api_errors"/"extraction_errors"
        # folders; every mutation failure - rule-based or LLM-based, API call
        # failures, response-extraction failures, reconstruction failures - is now
        # persisted here as full-detail JSON records, never as CSV).
        subfolder_path = os.path.join(self.output_path, "mutation_errors")
        os.makedirs(subfolder_path, exist_ok=True)

        # coverage
        subfolder_path = os.path.join(self.output_path, "coverage")
        os.makedirs(subfolder_path)
        with open(os.path.join(subfolder_path, "coverage.csv"), "w") as f:
            # Write the specified line to the file
            f.write("IterationNr;CoverageValue;CoverageName\n")

        # config
        subfolder_path = os.path.join(self.output_path, "configuration")
        os.makedirs(subfolder_path)

        # input space coverage
        subfolder_path = os.path.join(self.output_path, "input_space_coverage")
        os.makedirs(subfolder_path)
        with open(os.path.join(subfolder_path, "input_space_coverage.csv"), "w") as f:
            # Write the specified line to the file
            f.write("IterationNr;NrSeedsSent;Method;Coverage\n")
        with open(os.path.join(subfolder_path, "seeds_sent_to_model.csv"), "w") as f:
            # Write the specified line to the file
            f.write("IterationSent;PredictionProbability;SeedSentToModel\n")

        # seedpool
        subfolder_path = os.path.join(self.output_path, "seedpool")
        os.makedirs(subfolder_path)

        # additional information
        subfolder_path = os.path.join(self.output_path, "additional_information")
        os.makedirs(subfolder_path)

    def _temp_dir_to_mlflow_artifacts(self):
        """Uploads all files in the output directory to MLflow, preserving subfolders."""
        # Traverse all the files
        for root, _, files in os.walk(self.output_path):
            for file in files:
                file_path = os.path.join(root, file)
                path_parts = file_path.split(os.sep)
                base_folder = os.path.basename(self.output_path)  # e.g. "temp_out"

                # Where is "temp_out" in the path_parts?
                dir_index = path_parts.index(base_folder) + 1
                # This slice is for subdirectories under "temp_out",
                # ignoring the actual filename at the end:
                sub_folder_parts = path_parts[dir_index:-1]

                if len(sub_folder_parts) > 0:
                    rel_path_on_mlflow = os.path.join(*sub_folder_parts)
                else:
                    # No subfolders; store at the "top level" inside MLflow artifacts
                    rel_path_on_mlflow = ""

                # Now log the artifact to MLflow in that folder
                mlflow.log_artifact(local_path=file_path, artifact_path=rel_path_on_mlflow)

    def store_additional_information(self, **kwargs):
        """Saves all keyword arguments to a JSON file in the additional information directory.

        Args:
            **kwargs: Arbitrary keyword arguments to persist as JSON.
        """
        with open(os.path.join(self.output_path, "additional_information", "info.txt"), "w+") as f:
            json.dump(kwargs, f)

    def store_profiling_results(self, profile: Profile) -> None:
        """Stores the profiling results to a ``.prof`` file.

        Args:
            profile (Profile): The results from the profiling session.
        """
        results = pstats.Stats(profile)
        results.sort_stats(pstats.SortKey.TIME)
        results.dump_stats(os.path.join(self.output_path, "time", "results.prof"))

    def finalize(self, success: bool = True) -> None:
        """Finalises the logging session and exports all artifacts to MLflow.

        Args:
            success (bool): Whether the run completed successfully. Controls whether
                missing data raises exceptions during post-processing. Defaults to True.
        """
        # Compute missing information - handle failures gracefully
        self._compute_missing_information(require_complete_data=success)

        # Log failed mutations if available
        self._log_failed_mutations_to_mlflow()

        self._temp_dir_to_mlflow_artifacts()

        # Remove temp dir directory
        try:
            if os.path.exists(self.output_path):
                shutil.rmtree(self.output_path)
        except Exception:
            pass

    def _compute_missing_information(self, require_complete_data: bool = True) -> None:
        """Computes information that can only be derived after the fuzzing run has ended.

        Reads the test corpus and timing CSV files to compute summary metrics
        (e.g. number of error candidates found, average seconds per iteration) and
        logs them to MLflow.

        Args:
            require_complete_data (bool): If True, raises exceptions on missing or
                malformed data. If False, handles such cases gracefully and logs
                errors as MLflow tags. Defaults to True.
        """
        # Compute defectcorpus metrics
        defectcorpus_path = os.path.join(self.output_path, "defectcorpus", "defectcorpus.csv")
        if os.path.exists(defectcorpus_path):
            defectcorpus_df = pd.read_csv(defectcorpus_path, delimiter=";")
            mutation_columns = [col for col in defectcorpus_df.columns if col.startswith("Nr_")]
            if len(mutation_columns) > 0:
                defectcorpus_df["Sum_Mutations"] = defectcorpus_df[mutation_columns].sum(axis=1)

                # Sort rows primarily based on text and then nr mutations
                defectcorpus_df = defectcorpus_df.sort_values(by=["Original_Text", "Sum_Mutations"])
            mlflow.log_metric(key="nr_error_candidates_found", value=len(defectcorpus_df))

            # Log label flips per iteration
            if "Iteration" in defectcorpus_df.columns and len(defectcorpus_df) > 0:
                label_flips_per_iteration = (
                    defectcorpus_df.groupby("Iteration").size().reset_index(name="count")
                )
                for _, row in label_flips_per_iteration.iterrows():
                    mlflow.log_metric(
                        key="label_flips_per_iteration",
                        value=int(row["count"]),
                        step=int(row["Iteration"]),
                    )

            defectcorpus_df.to_csv(
                defectcorpus_path,
                mode="w",
                header=True,
                index=True,
                sep=";",
            )

        # Compute average time per iteration
        times_path = os.path.join(self.output_path, "time", "times.csv")
        if os.path.exists(times_path):
            try:
                times = pd.read_csv(times_path, delimiter=";")
                start_rows = times[times["Action"] == "Start main loop"]
                end_rows = times[times["Action"] == "End main loop"]

                if len(start_rows) > 0 and len(end_rows) > 0:
                    start_main_loop = float(start_rows["Timestamp"].iloc[0])
                    end_main_loop = float(end_rows["Timestamp"].iloc[0])

                    filtered_df = times[
                        times["Action"].str.contains("Fuzzing Loop Iteration", na=False)
                        & times["Action"].str.contains("-", na=False)
                    ]
                    total_nr_iterations = len(filtered_df)
                    if total_nr_iterations > 0:
                        secs_per_iteration = int(
                            (end_main_loop - start_main_loop) / total_nr_iterations
                        )
                        mlflow.log_metric(
                            key="avg_seconds_per_main_loop_iteration", value=secs_per_iteration
                        )
            except Exception as e:
                if require_complete_data:
                    raise
                mlflow.set_tag("time_compute_error", str(e)[:200])

    def _log_failed_mutations_to_mlflow(self) -> None:
        """Logs failed-mutation counts to MLflow and flushes any leftover failure detail.

        For every configured mutation instance, logs a per-mutation failure count
        (keyed by index + class name, so mutations sharing a class - e.g. two
        differently configured LLM mutations - no longer overwrite each other's
        metric) plus one combined ``failed_mutations_total`` metric.

        Individual failure records (full mutation settings + reason + complete
        original text +, for LLM mutations, the full raw response and echoed
        sentences) are normally persisted immediately via ``store_mutation_error``
        as soon as they happen (see ``Mutation.register_failed_mutation``). This
        method only flushes any records that a mutation instance was unable to
        persist immediately (e.g. because it was constructed without an
        ``mlflow_logger`` reference), so no failure detail is silently lost.
        """
        if self._mutation_list is None:
            return

        os.makedirs(os.path.join(self.output_path, "mutation_errors"), exist_ok=True)

        total_failed = 0
        for idx, mutation in enumerate(self._mutation_list):
            total_failed += mutation.number_of_failed_mutations
            mlflow.log_metric(
                key=f"failed_mutations_{idx}_{mutation.__class__.__name__}",
                value=mutation.number_of_failed_mutations,
            )
            for record in getattr(mutation, "failed_mutation_records", []):
                self.store_mutation_error(record)

        mlflow.log_metric(key="failed_mutations_total", value=total_failed)

    @staticmethod
    def _create_highlights_for_change(from_text: str, to_text: str) -> list:
        """Creates a list of opcodes that can be used in Label Studio.

        Args:
            from_text (str): The original text before the change.
            to_text (str): The text after the change.

        Returns:
            list: A list of opcode dictionaries compatible with Label Studio annotation
                format, describing deletions, insertions, and replacements.
        """
        res = []
        try:
            matcher = SequenceMatcher(
                None,
                from_text,
                to_text,
                autojunk=True,
            )
            diff = matcher.get_opcodes()
            for tag, i1, i2, j1, j2 in diff:
                if tag == "equal":
                    pass
                elif tag == "delete":
                    res.append(
                        {
                            "from_name": "mut_from_change",
                            "to_name": "mutated_from",
                            "type": "labels",
                            "value": {"start": i1, "end": i2, "labels": ["Deletion"]},
                        }
                    )
                elif tag == "replace":
                    res.append(
                        {
                            "from_name": "mut_from_change",
                            "to_name": "mutated_from",
                            "type": "labels",
                            "value": {"start": i1, "end": i2, "labels": ["Changed"]},
                        }
                    )
                    res.append(
                        {
                            "from_name": "cur_text_change",
                            "to_name": "current_text",
                            "type": "labels",
                            "value": {"start": j1, "end": j2, "labels": ["Changed"]},
                        }
                    )
                elif tag == "insert":
                    res.append(
                        {
                            "from_name": "cur_text_change",
                            "to_name": "current_text",
                            "type": "labels",
                            "value": {"start": j1, "end": j2, "labels": ["Insertion"]},
                        }
                    )
        except Exception:
            pass
        return res

    @staticmethod
    def _flatten_spec_for_readable_logging(spec: BaseModel, seperator: str = ".") -> dict:
        """Creates an MLflow-loggable parameter dictionary from a spec.

        The input spec (Pydantic model) is converted to a Python dict and then flattened
        so that nested objects are represented by a single compound key (e.g.
        ``"model.hidden_size"``).

        List values are expanded into individual entries. To ensure deterministic output,
        list entries are first sorted by a canonical JSON representation and then written
        with an index suffix (e.g. ``"mutations.0"``, ``"mutations.1"``). The resulting
        structure is flattened again to handle nested dictionaries inside list elements.

        Args:
            spec (StrictSpec): The spec to be logged.
            seperator (str): The separator used in the new keys. Defaults to ``"."``.

        Returns:
            dict: The flattened, MLflow-loggable dictionary.
        """

        # First flatten
        spec_dict = spec.model_dump(mode="json")
        flattened = MLFlowLogger._flatten(spec_dict, separator=seperator)  # type: ignore
        # Now change lists
        new_dict = dict()
        for key, value in flattened.items():
            if isinstance(value, list):
                # First sort the list
                sorted_list = sorted(
                    value,
                    key=lambda d: json.dumps(d, sort_keys=True),  # canonical order
                )
                # Now iterate the list and introduce index as new_key
                for idx, list_entry in enumerate(sorted_list):
                    new_key = key + seperator + str(idx)
                    new_dict[new_key] = list_entry
            else:
                new_dict[key] = value
        return MLFlowLogger._flatten(new_dict, separator=seperator)

    @staticmethod
    def _flatten(dictionary: dict, parent_key: str = "", separator: str = "/") -> dict:
        """Flattens a nested dict by concatenating keys.

        Nested mappings (i.e. values that are instances of ``MutableMapping``) are
        flattened recursively. Keys of nested items are prefixed with ``parent_key``
        and joined using ``separator``.

        Args:
            dictionary (dict): The dict to be flattened.
            parent_key (str): The parent key to prepend. Defaults to ``""``.
            separator (str): The separator used for the new compound keys.
                Defaults to ``"/"``.

        Returns:
            dict: The flattened dict with compound keys.
        """

        items = []
        for key, value in dictionary.items():
            new_key = parent_key + separator + key if parent_key else key
            if isinstance(value, MutableMapping):
                items.extend(MLFlowLogger._flatten(value, new_key, separator=separator).items())  # type: ignore
            else:
                items.append((new_key, value))
        return dict(items)
