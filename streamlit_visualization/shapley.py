"""SHAP value computation and MLflow logging for completed fuzzing runs.

This module provides a standalone CLI tool and reusable helpers for computing
token-level SHAP explanations for every seed pair in a fuzzing campaign's test
corpus. Results are serialized with `joblib` and logged back to the originating
MLflow run as `shap_values/` artifacts, making them available to the Streamlit
seed visualizer without recomputation.

## Key Components

| Symbol | Role |
|---|---|
| `compute_and_log()` | End-to-end pipeline: download corpus → compute SHAP → log to MLflow |
| `build_predict_logits()` | Wraps `ContainerWrapper.predict()` as a SHAP-compatible logit function |
| `_ShapTokenizer` | Adapts `ContainerWrapper.tokenize()` to the `shap.maskers.Text` interface |
| `_choose_run_interactively()` | Arrow-key terminal menu for selecting an MLflow run |

## Pipeline

```text
MLflow run (defectcorpus/defectcorpus.csv)
  │
  ▼
compute_and_log(run_id)
  ├── client.download_artifacts()     # fetch defectcorpus.csv
  ├── get_model_container(run_id)     # spin up ContainerWrapper
  ├── _ShapTokenizer(wrapper)         # tokenizer bridge for shap.maskers.Text
  ├── build_predict_logits(wrapper)   # SHAP-compatible predict function
  ├── shap.Explainer(predict_fn, masker, output_names=["NEGATIVE","POSITIVE"])
  │
  ├── For each row in test corpus:
  │     ├── explainer([Mutated_From])  →  sv_prev  →  {idx}_prev.joblib
  │     └── explainer([Current_Text]) →  sv_curr  →  {idx}_curr.joblib
  │
  ├── mlflow.log_artifacts(shap_dir, artifact_path="shap_values")
  └── unload_all_containers()
```

## Predict Function (`build_predict_logits`)

The SHAP explainer requires a function `f(texts) → ndarray(n, n_classes)`.
`build_predict_logits` returns such a function with two notable behaviors:

- **Deduplication** — duplicate texts in a SHAP masked batch are evaluated

  only once and results are re-expanded, reducing container round-trips.
- **Logit fallback** — if the model returns `logits` directly, they are used

  as-is; otherwise probabilities are converted via the logit transform
  `log(p / (1-p))` to keep SHAP values in a consistent numerical space.

## Tokenizer Bridge (`_ShapTokenizer`)

`shap.maskers.Text` requires a callable that accepts a string and returns an
object with `input_ids` and `offset_mapping` attributes. `_ShapTokenizer`
wraps `ContainerWrapper.tokenize()` and exposes its output through an
`Encoding` dict subclass that supports both attribute and key access.

## Artifact Layout

SHAP values are stored per seed index under the run's artifact directory:

```text
shap_values/
├── 0_prev.joblib    # SHAP Explanation for seed 0 before last mutation
├── 0_curr.joblib    # SHAP Explanation for seed 0 after last mutation
├── 1_prev.joblib
├── 1_curr.joblib
└── ...
```

All values are in **logit space**. Positive final logits indicate a POSITIVE
class prediction; negative logits indicate NEGATIVE.

## CLI Usage

```bash

### Interactive run selection (arrow-key menu)

python shapley.py --experiment Fuzzing

### Non-interactive with explicit run ID

python shapley.py --run-id <mlflow_run_id>
```
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"

import mlflow
import numpy as np
import pandas as pd
import questionary
import shap
from colorlog import ColoredFormatter
from joblib import dump
from pyfiglet import Figlet
from questionary import Choice, Style
from tqdm.auto import tqdm

from streamlit_visualization.model_container_utils import get_model_container, unload_all_containers

# ─────────────────────────────────────────────────────────────────────────────
# Logging configuration
# ─────────────────────────────────────────────────────────────────────────────
_LOG_LEVEL = logging.INFO

colored_formatter = ColoredFormatter(
    "%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(message)s%(reset)s",
    datefmt="%Y/%m/%d %H:%M:%S",
    log_colors={
        "DEBUG": "cyan",
        "INFO": "green",
        "WARNING": "yellow",
        "ERROR": "red",
        "CRITICAL": "red,bg_white",
    },
)

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(_LOG_LEVEL)
console_handler.setFormatter(colored_formatter)

root_logger = logging.getLogger()
root_logger.setLevel(_LOG_LEVEL)
root_logger.handlers.clear()
root_logger.addHandler(console_handler)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Questionary style
# ─────────────────────────────────────────────────────────────────────────────
qstyle = Style(
    [
        ("qmark", "fg:ansicyan"),
        ("question", "fg:ansimagenta bold"),
        ("pointer", "fg:ansigreen bold"),
        ("highlighted", "fg:ansigreen"),
        ("selected", "fg:ansiwhite bg:ansigreen"),
        ("answer", "fg:ansigreen bold"),
    ]
)


# ─────────────────────────────────────────────────────────────────────────────
# Interactive run selection
# ─────────────────────────────────────────────────────────────────────────────
def _choose_run_interactively(
    experiment_name: str = "Fuzzing",
    max_runs: int = 30,
) -> str | None:
    """Arrow-key menu for the most recent MLflow runs."""
    fig = Figlet(font="slant")
    banner_raw = fig.renderText("Shapley Values")
    max_width = max(len(line) for line in banner_raw.splitlines())
    top_padding = " " * max_width + "\n"
    banner = top_padding + banner_raw
    prompt = f"{banner}\nChoose an MLflow run (↑/↓, ⏎ to confirm):"

    logger.info("Fetching MLflow runs for experiment %s", experiment_name)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        logger.warning("No experiment named %r.", experiment_name)
        return None

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        max_results=max_runs,
        order_by=["start_time DESC"],
    )
    if runs.empty:
        logger.warning("Experiment %r has no runs.", experiment_name)
        return None

    run_ids = runs["run_id"].tolist()
    run_names = runs["tags.mlflow.runName"].fillna("(no name)").tolist()

    choices: list[Choice] = []
    for idx, (name, rid) in enumerate(zip(run_names, run_ids), start=1):
        title = f"{idx:2d}. {name}  [{rid[:8]}]"
        choices.append(Choice(title=title, value=rid))

    selected_id = questionary.select(
        prompt,
        choices=choices,
        qmark=">",
        style=qstyle,
    ).ask()

    logger.info("Selected run_id: %s", selected_id)
    return selected_id


# ─────────────────────────────────────────────────────────────────────────────
# SHAP helpers
# ─────────────────────────────────────────────────────────────────────────────
def _to_string(x) -> str:
    """Convert various input types to string."""
    if isinstance(x, str):
        return x
    if isinstance(x, (list, tuple)):
        return "".join(map(str, x))
    if isinstance(x, np.ndarray):
        return "".join(map(str, x.tolist()))
    return str(x)


class _ShapTokenizer:
    """Wraps ContainerWrapper.tokenize() for shap.maskers.Text compatibility."""

    def __init__(self, wrapper):
        """Initialises the _ShapTokenizer.

        Args:
            wrapper: Container wrapper providing ``tokenize()``.
        """
        self._wrapper = wrapper

    def __call__(self, text, return_offsets_mapping=True, **kwargs):
        """Tokenize a text into an encoding with ``input_ids`` and offsets."""
        result = self._wrapper.tokenize([text], return_offsets_mapping=return_offsets_mapping)

        class Encoding(dict):
            """Dict subclass that also allows attribute access."""

            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__
            __delattr__ = dict.__delitem__

        enc = Encoding()
        enc["input_ids"] = result["input_ids"][0] if result.get("input_ids") else []
        if return_offsets_mapping and result.get("offset_mapping"):
            enc["offset_mapping"] = result["offset_mapping"][0]
        return enc


def build_predict_logits(wrapper):
    """
    Returns a callable f(X) → ndarray(n_rows, n_classes) suitable for SHAP.
    Duplicate texts are evaluated only once (order preserved).

    Returns logits (raw model outputs before softmax) for better SHAP analysis.
    """

    def predict_fn(texts):
        # Normalise 'texts' to a Python list of strings
        if isinstance(texts, np.ndarray):
            batch = texts.tolist()
        elif isinstance(texts, (list, tuple)):
            batch = list(texts)
        else:  # single string
            batch = [texts]

        batch = [_to_string(t) for t in batch]

        # Stable de-duplication
        uniq = list(OrderedDict.fromkeys(batch))
        text_to_idx = {t: i for i, t in enumerate(uniq)}

        result = wrapper.predict(
            uniq,
            params={"return_logits": True, "return_activations": False, "batch_size": 128},
        )

        # Extract logits - should be list of [neg_logit, pos_logit] per sample
        raw_logits = result.get("logits")

        if raw_logits is not None:
            # Convert to numpy array: shape (n_samples, 2)
            logits_2d = np.array(raw_logits, dtype=float)

            # Handle edge case: if shape is wrong, try to reshape
            if logits_2d.ndim == 1:
                # Single sample case or flat array
                if len(logits_2d) == 2:
                    logits_2d = logits_2d.reshape(1, 2)
                else:
                    # Assume alternating [neg, pos, neg, pos, ...]
                    logits_2d = logits_2d.reshape(-1, 2)
        else:
            # Fallback: convert probabilities to logits
            logger.warning("Logits not available from model, converting from probabilities")

            predictions = result["predictions"]
            confidences = np.asarray(result["probabilities"], dtype=float).ravel()

            # Convert confidence to P(positive)
            probs_positive = np.array(
                [
                    conf if pred == "positive" else (1 - conf)
                    for pred, conf in zip(predictions, confidences)
                ]
            )

            # Clip to avoid log(0) issues
            eps = 1e-7
            probs_positive = np.clip(probs_positive, eps, 1 - eps)

            # Convert to logits: logit = log(p / (1-p))
            logit_positive = np.log(probs_positive / (1 - probs_positive))
            logit_negative = -logit_positive

            logits_2d = np.column_stack([logit_negative, logit_positive])

        # Re-expand back to original batch shape
        logits_full = np.vstack([logits_2d[text_to_idx[t]] for t in batch])

        return logits_full

    return predict_fn


# ─────────────────────────────────────────────────────────────────────────────
# Main computation and logging
# ─────────────────────────────────────────────────────────────────────────────
def compute_and_log(run_id: str) -> None:
    """
    Compute SHAP values for a completed fuzzing run and log them to MLflow.

    Steps:
        1. Download the run's test-corpus CSV.
        2. Load the corresponding model container + tokenizer.
        3. Compute SHAP values for each (original, mutated) text pair.
        4. Log SHAP artifacts to MLflow.
        5. Tear down containers.

    """
    client = mlflow.tracking.MlflowClient()

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Download test corpus
        logger.info("Downloading test corpus artifacts...")
        local_dir = client.download_artifacts(run_id, "defectcorpus", tmp)
        df = pd.read_csv(Path(local_dir) / "defectcorpus.csv", sep=";")
        logger.info("Loaded %d corpus rows", len(df))

        # 2. Prep model / tokenizer / SHAP explainer
        logger.info("Loading model container and tokenizer...")
        wrapper = get_model_container(run_id)
        tokenizer = _ShapTokenizer(wrapper)
        predict_fn = build_predict_logits(wrapper)

        masker = shap.maskers.Text(tokenizer)
        explainer = shap.Explainer(
            predict_fn, masker, output_names=["NEGATIVE", "POSITIVE"], silent=True
        )
        logger.info("SHAP explainer initialized")

        # 3. Compute SHAP values
        shap_dir = Path(tmp) / "shap_values"
        shap_dir.mkdir(exist_ok=True)

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Computing SHAP", unit="pair"):
            prev_txt = str(row["Mutated_From"])
            curr_txt = str(row["Current_Text"])

            sv_prev = explainer([prev_txt])
            sv_curr = explainer([curr_txt])

            dump(sv_prev, shap_dir / f"{idx}_prev.joblib")
            dump(sv_curr, shap_dir / f"{idx}_curr.joblib")

        # 4. Log artifacts to MLflow
        logger.info("Logging SHAP artifacts to MLflow...")
        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifacts(str(shap_dir), artifact_path="shap_values")

        logger.info("Finished logging artifacts for run_id=%s", run_id)

    # 5. Cleanup
    unload_all_containers()
    logger.info("Cleanup complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute & log SHAP values for a fuzzing run")
    parser.add_argument(
        "--run-id",
        help="MLflow run ID (omit for interactive selection)",
    )
    parser.add_argument(
        "--experiment",
        default="Fuzzing",
        help="MLflow experiment name used when --run-id is not given",
    )
    args = parser.parse_args()

    # Same order as the dashboard: MLflow reads MLFLOW_TRACKING_URI (set by
    # docker-compose) on its own. Without it, use the per-user MLflow container
    # that multi-user hosts start as fuzz-mlflow-<user>.
    username = os.getenv("USERNAME") or os.getenv("USER")
    if not os.getenv("MLFLOW_TRACKING_URI") and username:
        mlflow.set_tracking_uri(f"http://fuzz-mlflow-{username}:5005/")

    run_id = args.run_id or _choose_run_interactively(args.experiment)
    if not run_id:
        logger.info("No run selected; exiting.")
        sys.exit(0)

    compute_and_log(run_id)
