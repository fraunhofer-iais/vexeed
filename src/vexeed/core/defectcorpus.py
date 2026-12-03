"""Defect corpus persisting seeds that triggered the oracle."""

from __future__ import annotations

import csv
import os
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from vexeed.core.seed import FuzzingSeed
    from vexeed.interfaces.resource import Resource
from vexeed.utils.mlflow_logger import MLFlowLogger


class DefectCorpus:
    """Represents the defect corpus and provides methods to store defect seeds.

    Every seed that triggers the oracle (i.e. is flagged as a defect/jailbreak)
    is appended as a row to a CSV file on disk (``defectcorpus/defectcorpus.csv``
    under the MLflow run's output path), together with per-mutation-type counts
    and, optionally, a snapshot of its mutation history.
    """

    def __init__(
        self,
        initial_seeds: np.ndarray,
        mlflow_logger: MLFlowLogger,
        history_depth: int = 1,
    ) -> None:
        """Initialises the DefectCorpus.

        Args:
            initial_seeds (np.ndarray): The initial seeds.
                Shape: (initialPoolsize,), dtype: object.
            mlflow_logger (MLFlowLogger): The MLflow logger instance.
            history_depth (int): Number of past mutation steps to persist per
                defect seed.  Must match the ``history_depth`` used by the
                corresponding ``SeedPool``.  Defaults to 1 (legacy behaviour).
        """
        # Dictionary that keeps track of error counts, one entry per distinct
        # original resource in the initial seed population, initialised to 0.
        self._org_resource_err_counts: dict[Resource, int] = {
            initial_seeds[idx].origin_resource: 0 for idx, _ in np.ndenumerate(initial_seeds)
        }

        self.mlflow_logger = mlflow_logger
        self._mutation_list = mlflow_logger.mutation_list
        self._output_path = mlflow_logger.output_path
        self._history_depth = history_depth
        self._create_defect_corpus_dir_and_initialize()

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    def add_defect(self, seed_to_store: FuzzingSeed, iteration_nr: int, batch_index: int) -> None:
        """Adds the seed to the defect corpus.

        Increments the error count for the seed's original resource and
        appends a row describing the defect to the on-disk CSV file.

        Args:
            seed_to_store (FuzzingSeed): The seed that will be stored.
            iteration_nr (int): The current iteration number when the defect was found.
            batch_index (int): The batch index within the current iteration.
        """
        # Track the count
        self._org_resource_err_counts[seed_to_store.origin_resource] += 1
        # now store
        self._store_permanently(
            seed_to_store=seed_to_store, iteration_nr=iteration_nr, batch_index=batch_index
        )

    def get_batch_original_seed_scores(self, batches: np.ndarray) -> np.ndarray:
        """Returns how many times each original seed is represented in the defect corpus.

        Args:
            batches (np.ndarray): A 2D numpy array of fuzzing seeds.
                Shape: (poolsize, batchsize), dtype: object.

        Returns:
            np.ndarray: For each fuzzing seed in ``batches``, the number of times
                the corresponding original resource appears in the defect corpus.
                Same shape as the input. Shape: (poolsize, batchsize), dtype: int.
        """
        scores = np.empty_like(batches, dtype=int)
        for ind in np.nditer(batches):
            scores[ind] = self._org_resource_err_counts[batches[ind]["origin_resource"]]  # type: ignore
        return scores

    # ------------------------------------------------------------------ #
    # Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _history_columns(self) -> list[str]:
        """Returns the ordered list of extra CSV column names for history depth > 1.

        For each k in [2 .. history_depth] the pair
        ``(History_Text_k, History_Mut_{k-1})`` is appended, where:

        * ``History_Text_k``  = ``_resource_history[k].value``
          (the text *k* mutations before the defect)
        * ``History_Mut_{k-1}`` = ``_mutation_history[k-1]``
          (the mutation that converted ``History_Text_k`` into
          ``History_Text_{k-1}`` / ``Mutated_From`` when k == 2)
        """
        cols: list[str] = []
        for k in range(2, self._history_depth + 1):
            cols.append(f"History_Text_{k}")
            cols.append(f"History_Mut_{k - 1}")
        return cols

    def _store_permanently(
        self, seed_to_store: FuzzingSeed, iteration_nr: int, batch_index: int
    ) -> None:
        """Writes a defect seed row to the defect corpus CSV file.

        Args:
            seed_to_store (FuzzingSeed): The seed to persist.
            iteration_nr (int): The iteration number when the defect was found.
            batch_index (int): The batch index within the current iteration.
        """
        assert self._mutation_list is not None

        last_mutation_obj = seed_to_store.last_applied_mutation
        last_mutation_label = str(last_mutation_obj) if last_mutation_obj is not None else ""

        # Build row fully BEFORE opening the file
        mutated_from = seed_to_store.get_resource_from_history(1)
        row = [
            iteration_nr,
            batch_index,
            seed_to_store.label,
            seed_to_store.org_pred_prob,
            seed_to_store.cur_prediction,
            seed_to_store.cur_pred_prob,
            seed_to_store.previous_prediction,
            seed_to_store.previous_pred_prob,
            seed_to_store.current_resource.value,
            seed_to_store.origin_resource.value,
            # Mutated_From: previous value may be None on first write
            mutated_from.value if mutated_from is not None else "",
            last_mutation_label,  # Last_Mutation (string)
            seed_to_store._mutation_count,  # Choosen_For_Mutation
        ]
        # One column per configured mutation type, counting how many times it
        # was applied along this seed's lineage.
        for mutation in self._mutation_list:
            row.append(seed_to_store._mutation_type_count.get(str(mutation), 0))

        # ── History snapshots (k = 2 … history_depth) ─────────────────── #
        for k in range(2, self._history_depth + 1):
            res = seed_to_store.get_resource_from_history(k)
            row.append(res.value if res is not None else "")

            mut = seed_to_store.get_mutation_from_history(k - 1)
            row.append(str(mut) if mut is not None else "")
        # ──────────────────────────────────────────────────────────────── #

        out_path = os.path.join(self._output_path, "defectcorpus", "defectcorpus.csv")
        with open(out_path, "a", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(row)

    def _create_defect_corpus_dir_and_initialize(self) -> None:
        """Creates the defect corpus directory and initialises the CSV file with headers."""
        assert self._mutation_list is not None
        subfolder_path = os.path.join(self._output_path, "defectcorpus")
        os.makedirs(subfolder_path)
        with open(os.path.join(subfolder_path, "defectcorpus.csv"), "w", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            mutation_nr_list = [f"Nr_{mutation!s}" for mutation in self._mutation_list]
            writer.writerow(
                [
                    "Iteration",
                    "Batch_Index",
                    "Label",
                    "Original_Prediction_Prob",
                    "Current_Prediction",
                    "Current_Prediction_Prob",
                    "Last_Prediction",
                    "Last_Prediction_Prob",
                    "Current_Text",
                    "Original_Text",
                    "Mutated_From",
                    "Last_Mutation",
                    "Choosen_For_Mutation",
                ]
                + mutation_nr_list
                + self._history_columns()
            )
