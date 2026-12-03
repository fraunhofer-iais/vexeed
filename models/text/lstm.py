"""
This module provides a training entrypoint.
Model: LSTM for Sentiment Analysis

Local dependency required in config:
    dependencies:
      local:
        - models/text/lstm_utils.py
"""

import sys
from typing import Any

import torch
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import ColSpec, ParamSchema, ParamSpec, Schema

sys.path.append("..")
from base_model import BaseModel
from lstm_utils import LstmTrain


class LstmForSentimentAnalysis(BaseModel):
    """
    LSTM implementation for binary sentiment analysis.

    Wraps :class:`LstmTrain` to satisfy the :class:`BaseModel` interface so
    it can be used transparently in fuzzing and Best-of-N campaigns.

    Unlike DistilBERT this model is trained from scratch inside ``setup()``,
    so ``train_data`` must be supplied during registration.

    Attributes:
        _trainer (LstmTrain): Training/inference wrapper (set after setup()).
        device (torch.device): Computation device (CPU or CUDA).
    """

    def __init__(self) -> None:
        """Initialises an untrained LSTM sentiment analysis model."""
        self._trainer: LstmTrain | None = None
        self.device: torch.device | None = None

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    def setup(
        self,
        datasets: dict[str, dict[str, dict[str, list[str]] | None]] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, float] | None:
        """Train the LSTM model and optionally evaluate on test data.

        This method is the main entry point for model initialisation. It handles:
        - Building the LSTM trainer with the provided hyperparameters.
        - Training the model on the supplied training data.
        - Optionally evaluating the trained model on test data.

        Args:
            datasets: Optional nested dictionary with the following structure:
                {
                    'train_data': {
                        'input':  {'review': ['text1', 'text2', ...]},  # required for training
                        'labels': {'sentiment': ['positive', 'negative', ...]}
                    },
                    'test_data': {
                        'input':  {'review': ['text1', ...]},           # required if evaluate=True
                        'labels': {'sentiment': ['positive', ...]}
                    }
                }
                The inner 'input' and 'labels' values are single-column dicts
                (column-name → list of values). Only the first column is used.

            params: Optional dictionary of hyperparameters and control flags:

                | Key           | Type  | Default    | Description                        |
                |---------------|-------|------------|------------------------------------|
                | lstm_layers   | int   | 2          | Number of stacked LSTM layers      |
                | hidden_dim    | int   | 256        | LSTM hidden state size             |
                | embedding_dim | int   | 64         | Token embedding dimension          |
                | drop_prob     | float | 0.5        | Dropout probability                |
                | batch_size    | int   | 50         | Training batch size                |
                | num_epochs    | int   | 5          | Number of training epochs          |
                | lr            | float | 0.001      | Adam optimiser learning rate       |
                | evaluate      | bool  | False      | Run evaluation after training      |
                | average       | str   | 'weighted' | Metric averaging strategy          |

        Returns:
            Optional[Dict[str, float]]: Evaluation metrics dict when ``evaluate=True``
            and test data is provided, containing:
                - accuracy  (float)
                - precision (float)
                - recall    (float)
                - fscore    (float)
            Returns ``None`` otherwise.
        """
        # ------------------------------------------------------------------ #
        # 0. Defaults                                                          #
        # ------------------------------------------------------------------ #
        # Ensure params and datasets are always dicts so every .get() below
        # is safe without having to guard against None explicitly.
        params = params or {}
        datasets = datasets or {}

        # ------------------------------------------------------------------ #
        # 1. Device setup                                                      #
        # ------------------------------------------------------------------ #
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ------------------------------------------------------------------ #
        # 2. Build the LSTM trainer with hyperparameters                      #
        # ------------------------------------------------------------------ #
        # All hyperparameters are optional; sensible defaults are applied when
        # a key is absent from params.
        self._trainer = LstmTrain(
            lstm_layers=int(params.get("lstm_layers", 2)),
            hidden_dim=int(params.get("hidden_dim", 256)),
            output_dim=1,  # binary classification
            embedding_dim=int(params.get("embedding_dim", 64)),
            drop_prob=float(params.get("drop_prob", 0.5)),
        )

        # ------------------------------------------------------------------ #
        # 3. Extract training data                                             #
        # ------------------------------------------------------------------ #
        # datasets["train_data"]["input"] / ["labels"] arrive as single-column
        # dicts: {"column_name": [value, ...]}. We take the first (and only)
        # column's list so the trainer receives plain List[str] objects.
        train_data = datasets.get("train_data") or {}

        train_inputs_raw = train_data.get("input")
        train_labels_raw = train_data.get("labels")

        # Flatten dict[col → list] → list  (single-column assumption)
        train_inputs: list[str] | None = (
            list(train_inputs_raw.values())[0] if train_inputs_raw else None
        )
        train_labels: list[str] | None = (
            list(train_labels_raw.values())[0] if train_labels_raw else None
        )

        # Training data is mandatory for an LSTM; without it we cannot proceed.
        if train_inputs is None or train_labels is None:
            raise ValueError(
                "No training data provided. "
                "'train_data' with 'input' and 'labels' keys is required to train the LSTM model."
            )

        # ------------------------------------------------------------------ #
        # 4. Train the model                                                 #
        # ------------------------------------------------------------------ #
        print(f"Training LSTM on {len(train_inputs)} samples...")
        self._trainer.fit(
            X_train=list(train_inputs),
            Y_train=list(train_labels),
            batch_size=int(params.get("batch_size", 50)),
            num_epochs=int(params.get("num_epochs", 5)),
            lr=float(params.get("lr", 0.001)),
        )
        print("LSTM model trained successfully.")

        # ------------------------------------------------------------------ #
        # 5. Early return when evaluation is not requested                   #
        # ------------------------------------------------------------------ #
        if not bool(params.get("evaluate", False)):
            return None

        # ------------------------------------------------------------------ #
        # 6. Extract test data (only reached when evaluate=True)             #
        # ------------------------------------------------------------------ #
        test_data = datasets.get("test_data") or {}

        test_inputs_raw = test_data.get("input")
        test_labels_raw = test_data.get("labels")

        # Same flattening as training data above.
        test_inputs: list[str] | None = (
            list(test_inputs_raw.values())[0] if test_inputs_raw else None
        )
        test_labels: list[str] | None = (
            list(test_labels_raw.values())[0] if test_labels_raw else None
        )

        # Evaluation without test data is a no-op; warn and return gracefully.
        if test_inputs is None or test_labels is None:
            raise ValueError(
                "'evaluate=True' was set but no test data was provided. "
                "Supply 'test_data' with 'input' and 'labels' keys, or set 'evaluate=False'."
            )

        # ------------------------------------------------------------------ #
        # 7. Evaluate and return metrics                                       #
        # ------------------------------------------------------------------ #
        print(f"Evaluating on test data ({len(test_inputs)} samples)...")
        metrics = self.evaluate(list(test_inputs), list(test_labels), params)
        print(f"Evaluation complete. Metrics: {metrics}")
        return metrics

    def predict(
        self,
        input_data: str | list[str],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Generate sentiment predictions for one or more texts.

        Args:
            input_data: A single text string or a list of input texts.
            params: Must include ``return_activations`` (bool) and
                ``return_logits`` (bool). Optionally ``batch_size`` (int, default 64).

        Returns:
            Dictionary with keys:

            * ``predictions``  – ``List[str]``: ``"positive"`` / ``"negative"``
            * ``probabilities`` – ``List[float]``: confidence scores (max prob)
            * ``logits``        – always ``None`` (LSTM uses sigmoid, not raw logits)
            * ``activations``   – ``List[torch.Tensor]`` if requested, else ``None``
        """
        self._validate_params(params)

        if self._trainer is None or self._trainer.model is None:
            raise RuntimeError(
                "Model must be initialized before predicting. "
                "Call setup() with training data first."
            )

        if isinstance(input_data, str):
            input_data = [input_data]

        batch_size = int(params.get("batch_size", 64))
        return_activations = bool(params["return_activations"])

        if return_activations:
            predictions, probabilities, activations = self._trainer.predict_with_activations(
                list(input_data), batch_size=batch_size
            )
        else:
            predictions, probabilities = self._trainer.predict(
                list(input_data), batch_size=batch_size
            )
            activations = None

        return {
            "predictions": predictions,
            "probabilities": probabilities,
            "logits": None,  # LSTM architecture does not expose raw logits
            "activations": activations,
        }

    def get_signature(self) -> ModelSignature:
        """Return the MLflow model signature for the LSTM sentiment model."""
        return ModelSignature(
            inputs=Schema([ColSpec("string", "value")]),
            outputs=Schema(
                [
                    ColSpec("string", "predictions"),
                    ColSpec("double", "probabilities"),
                ]
            ),
            params=ParamSchema(
                [
                    ParamSpec("return_activations", "boolean", default=False),
                    ParamSpec("return_logits", "boolean", default=False),
                    ParamSpec("batch_size", "long", default=64),
                ]
            ),
        )

    # ------------------------------------------------------------------
    # Helpers (mirrors DistilBERT structure)
    # ------------------------------------------------------------------

    def evaluate(
        self,
        X_test: list[str],
        y_true: list[str],
        params: dict[str, Any],
    ) -> dict[str, float]:
        """Evaluate model performance on labelled test data.

        Args:
            X_test: Test input texts.
            y_true: Ground-truth labels (``"positive"`` / ``"negative"``).
            params: Must not be ``None``. Supports ``batch_size`` and ``average``.

        Returns:
            Dictionary with ``accuracy``, ``precision``, ``recall``, ``fscore``.
        """
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support

        if params is None:
            raise ValueError(
                "The 'params' argument is required for evaluation. "
                "Please provide a parameter dictionary."
            )

        result = self.predict(
            X_test,
            params={
                "return_activations": False,
                "return_logits": False,
                "batch_size": int(params.get("batch_size", 64)),
            },
        )
        y_pred = result["predictions"]

        acc = accuracy_score(y_true, y_pred)
        precision, recall, fscore, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            average=params.get("average", "weighted"),
            zero_division=0,
        )

        return {
            "accuracy": float(acc),
            "precision": float(precision),
            "recall": float(recall),
            "fscore": float(fscore),
        }

    def _validate_params(self, params: dict[str, Any] | None) -> None:
        """Validate that all required prediction parameters are present.

        Args:
            params: Parameter dictionary to validate.

        Raises:
            ValueError: If ``params`` is ``None`` or missing required keys.
        """
        if params is None:
            raise ValueError(
                "The 'params' argument is required and cannot be None. "
                "Please provide a dictionary with prediction parameters."
            )
        required = ["return_activations", "return_logits"]
        missing = [p for p in required if p not in params]
        if missing:
            raise ValueError(
                f"Missing required parameters: {missing}. "
                f"The 'params' dictionary must include: {required}"
            )
