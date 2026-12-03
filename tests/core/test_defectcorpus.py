"""Tests for ``vexeed.core.defectcorpus.DefectCorpus``."""

from __future__ import annotations

import csv
import os

import numpy as np

from vexeed.core.defectcorpus import DefectCorpus


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.reader(f, delimiter=";"))


def test_creates_csv_with_header(seed_batch, fake_mlflow_logger):
    DefectCorpus(seed_batch, fake_mlflow_logger, history_depth=2)

    path = os.path.join(fake_mlflow_logger.output_path, "defectcorpus", "defectcorpus.csv")
    rows = _read_csv(path)
    assert len(rows) == 1
    header = rows[0]
    assert header[:3] == ["Iteration", "Batch_Index", "Label"]
    assert "Nr_AppendMutation-!" in header
    assert "Nr_FailingMutation" in header
    # history_depth == 2 adds one (text, mutation) column pair
    assert header[-2:] == ["History_Text_2", "History_Mut_1"]


def test_add_defect_appends_row_and_counts(seed_batch, fake_mlflow_logger, append_mutation):
    corpus = DefectCorpus(seed_batch, fake_mlflow_logger, history_depth=1)

    parent = seed_batch[0, 0]
    child = parent.mutate(append_mutation, random_seed=0)
    child.update_prediction("negative", 0.7)
    corpus.add_defect(child, iteration_nr=3, batch_index=1)

    assert corpus._org_resource_err_counts[parent.origin_resource] == 1
    # Other originals remain untouched
    others = [s.origin_resource for _, s in np.ndenumerate(seed_batch) if s is not parent]
    assert all(corpus._org_resource_err_counts[o] == 0 for o in others)

    rows = _read_csv(
        os.path.join(fake_mlflow_logger.output_path, "defectcorpus", "defectcorpus.csv")
    )
    assert len(rows) == 2
    row = dict(zip(rows[0], rows[1]))
    assert row["Iteration"] == "3"
    assert row["Batch_Index"] == "1"
    assert row["Label"] == "positive"
    assert row["Current_Prediction"] == "negative"
    assert row["Current_Text"] == "good movie!"
    assert row["Original_Text"] == "good movie"
    assert row["Mutated_From"] == "good movie"
    assert row["Last_Mutation"] == str(append_mutation)
    assert row["Nr_AppendMutation-!"] == "1"
    assert row["Nr_FailingMutation"] == "0"
