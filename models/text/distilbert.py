"""
This module provides a training entrypoint.
Model: Transformers - DistilbertForSequenceAnalysis
"""

import logging
import sys
import time
from typing import Any

import torch
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import ColSpec, ParamSchema, ParamSpec, Schema
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from transformers.tokenization_utils_base import BatchEncoding

sys.path.append("..")
from base_model import BaseModel

logger = logging.getLogger(__name__)


def _inference_context():
    """Return the best available inference context across PyTorch versions."""
    inference_mode = getattr(torch, "inference_mode", None)
    return inference_mode() if inference_mode is not None else torch.no_grad()


class DistilbertForSentimentAnalysis(BaseModel):
    """
    DistilBERT implementation for binary sentiment analysis.

    This class provides a complete pipeline for sentiment classification using
    HuggingFace's pre-trained DistilBERT model. It supports:
    - Loading pre-trained models
    - Batch prediction with activation extraction
    - Evaluation on test datasets
    - GPU acceleration

    Attributes:
        MODEL_NAME (str): HuggingFace model identifier.
        tokenizer (PreTrainedTokenizer): HuggingFace tokenizer instance.
        model (PreTrainedModel): The DistilBERT model.
        device (torch.device): Computation device (CPU or CUDA).
    """

    MODEL_NAME: str = "danlupu/sentiment-analysis"

    def __init__(self):
        """Initialize the DistilBERT sentiment analysis model."""
        self.model_name = self.MODEL_NAME
        self.tokenizer: PreTrainedTokenizer | None = None
        self.model: PreTrainedModel | None = None
        self.device: torch.device | None = None

    def load(self, **kwargs) -> None:
        """
        Load and initialize the DistilBERT model and tokenizer.

        This method:
        - Loads the pre-trained tokenizer from HuggingFace
        - Initializes the model with sequence classification head
        - Moves the model onto the available device (CPU or GPU)
        - Configures the model for inference

        Args:
            **kwargs: Additional arguments passed to model loading:
                - torch_dtype: Override default dtype
                - device_map: Custom device mapping
                - Any other arguments accepted by AutoModelForSequenceClassification

        Raises:
            Exception: If model or tokenizer loading fails.
        """
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading model '{self.model_name}' onto {self.device}")

        # Load model.  Hidden states are required by the neuron-activation
        # coverage strategies, so enable them on the model configuration.
        # The per-call flag in ``predict`` remains the final source of
        # truth and allows normal predictions to avoid the extra memory
        # cost when activations are not requested.
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name, **kwargs)
        self.model.config.output_hidden_states = True

        assert self.model is not None, "Failed to load model"

        # Avoid flash attention errors
        if hasattr(self.model, "base_model"):
            self.model.base_model._use_flash_attention_2 = False

        self.model = self.model.to(self.device)
        self.model.eval()

        self._log_model_structure()

    def _log_model_structure(self) -> None:
        """Log diagnostic information about the loaded model's module tree.

        Kept intentionally verbose. Confirmed (via production logs) that
        this model is a standard ``DistilBertForSequenceClassification``
        whose ``forward()`` does not populate ``hidden_states`` even when
        ``output_hidden_states=True`` is passed explicitly -- a library-
        level regression in the installed ``transformers`` version, not a
        module-lookup issue. These logs make future regressions easy to
        diagnose without needing to reproduce interactively.
        """
        assert self.model is not None
        try:
            logger.info(f"[model-structure] type: {type(self.model)}")
            logger.info(
                f"[model-structure] architectures: "
                f"{getattr(self.model.config, 'architectures', None)}"
            )
            logger.info(
                f"[model-structure] base_model_prefix: "
                f"{getattr(self.model, 'base_model_prefix', None)!r}"
            )
            direct_children = [(n, type(m).__name__) for n, m in self.model.named_children()]
            logger.info(f"[model-structure] direct children: {direct_children}")
        except Exception:
            logger.exception("[model-structure] Failed to log model structure")

    def get_signature(self) -> ModelSignature:
        """
        Return the MLflow model signature for DistilBERT.

        The signature defines the expected parameters for prediction, which are
        used by MLflow for model validation and documentation.

        Returns:
            ModelSignature: Signature with parameter schema including:
                - return_activations (bool, default=False): Return hidden states.
                - return_logits (bool, default=False): Return raw logits.
                - batch_size (int, default=64): Inference batch size.

        """
        signature = ModelSignature(
            inputs=Schema([ColSpec("string", "value")]),
            outputs=Schema(
                [
                    ColSpec("string", "predictions"),
                    ColSpec("double", "probabilities"),
                    # logits and activations are optional and complex nested structures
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
        return signature

    def _get_label_mapping(self) -> dict[int, str]:
        """
        Get the mapping from model output indices to sentiment labels.

        Returns:
            Dictionary mapping class indices to string labels:
                - 0: 'negative'
                - 1: 'positive'

        """
        return {0: "negative", 1: "positive"}

    def _tokenize_inputs(self, batch_inputs: list[str]) -> BatchEncoding:
        """
        Tokenize input texts for model consumption.

        Args:
            batch_inputs: Current batch of texts to tokenize.

        Returns:
            BatchEncoding: Tokenized inputs with tensors on the correct device.

        Raises:
            AssertionError: If tokenizer or device is not initialized.
        """
        assert self.tokenizer is not None, "Tokenizer must be initialized"
        assert self.device is not None, "Device must be initialized"

        return self.tokenizer(batch_inputs, truncation=True, padding=True, return_tensors="pt").to(
            self.device
        )

    def _locate_base_transformer(self) -> torch.nn.Module | None:
        """Find the inner encoder module anywhere in the module tree.

        Searches recursively by type (``isinstance(module, PreTrainedModel)``)
        rather than by ``base_model_prefix`` name matching, so it stays
        correct even if a checkpoint's prefix is misconfigured.

        Returns:
            The inner encoder module, or None if no such submodule exists.
        """
        assert self.model is not None
        for module in self.model.modules():
            if module is not self.model and isinstance(module, PreTrainedModel):
                return module
        return None

    def _capture_hidden_states_via_hooks(
        self, tokenized_inputs: BatchEncoding
    ) -> tuple[torch.Tensor, ...] | None:
        """Capture per-layer hidden states via forward hooks.

        Used as a last-resort fallback when a given ``transformers``
        version fails to populate ``hidden_states`` on its ``ModelOutput``
        despite ``output_hidden_states=True`` being requested (a confirmed,
        version-specific library regression rather than a module-lookup
        issue -- the model itself is a standard
        ``DistilBertForSequenceClassification``).

        Hooks are attached directly to the embeddings module and each
        transformer block, which is architecturally guaranteed for
        DistilBERT (``<base>.embeddings`` and
        ``<base>.transformer.layer``). The resulting tuple matches the
        canonical ``hidden_states`` layout: embedding output followed by
        the output of each transformer block.

        Returns:
            Tuple of hidden-state tensors, or None if the expected
            embeddings/layer structure is not present (e.g. a future or
            differently-structured checkpoint).
        """
        assert self.model is not None

        base_transformer = self._locate_base_transformer()
        if base_transformer is None:
            return None

        embeddings = getattr(base_transformer, "embeddings", None)
        transformer = getattr(base_transformer, "transformer", None)
        layer_modules = getattr(transformer, "layer", None)
        if embeddings is None or layer_modules is None:
            return None

        captured: list[torch.Tensor] = []

        def capture_tensor(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            output_tensor = output[0] if isinstance(output, (tuple, list)) else output
            if torch.is_tensor(output_tensor):
                captured.append(output_tensor)

        hooks = [embeddings.register_forward_hook(capture_tensor)]
        hooks += [layer.register_forward_hook(capture_tensor) for layer in layer_modules]

        try:
            with _inference_context():
                self.model(
                    **tokenized_inputs,
                    output_hidden_states=False,
                    output_attentions=False,
                    return_dict=True,
                )
        finally:
            for hook in hooks:
                hook.remove()

        expected_length = len(layer_modules) + 1  # embeddings + each block
        if len(captured) != expected_length:
            logger.warning(
                f"[activations] Hook capture produced {len(captured)} tensors, "
                f"expected {expected_length}. Returning what was captured."
            )

        return tuple(captured) if captured else None

    def _extract_hidden_states(self, tokenized_inputs: BatchEncoding) -> tuple[torch.Tensor, ...]:
        """Retrieve per-layer hidden states reliably across transformers versions.

        Tries, in order:
            1. The classification wrapper's own ``ModelOutput.hidden_states``.
            2. The inner encoder module's ``ModelOutput.hidden_states``.
            3. Forward hooks on the embeddings and transformer-block
               modules, which work even when a given ``transformers``
               version fails to populate ``hidden_states`` on either
               ``ModelOutput`` (a confirmed, version-specific library
               regression observed in production).

        Raises:
            RuntimeError: If hidden states cannot be obtained by any of
                the above methods.
        """
        assert self.model is not None

        outputs = self.model(
            **tokenized_inputs,
            output_hidden_states=True,
            output_attentions=False,
            return_dict=True,
        )
        hidden_states = getattr(outputs, "hidden_states", None)

        if hidden_states is None:
            base_transformer = self._locate_base_transformer()
            if base_transformer is not None:
                base_outputs = base_transformer(
                    **tokenized_inputs,
                    output_hidden_states=True,
                    output_attentions=False,
                    return_dict=True,
                )
                hidden_states = getattr(base_outputs, "hidden_states", None)

        if hidden_states is None:
            logger.debug(
                "[activations] ModelOutput.hidden_states unavailable from wrapper and "
                "base transformer; falling back to forward hooks."
            )
            hidden_states = self._capture_hidden_states_via_hooks(tokenized_inputs)

        if hidden_states is None:
            self._log_model_structure()
            raise RuntimeError(
                "Activations were requested, but hidden states could not be "
                "obtained from the classification wrapper, its inner encoder "
                "module, or forward hooks. Check that the model is a "
                "transformer sequence-classification model and that its "
                "output_hidden_states configuration is enabled "
                f"(config={self.model.config.output_hidden_states!r})."
            )

        return hidden_states

    def predict(self, input_data: str | list[str], params: dict[str, Any]) -> dict[str, Any]:
        """
        Generate sentiment predictions for input texts.

        This method handles both single and batch predictions, with optional
        extraction of hidden layer activations and raw logits.

        Args:
            input_data: Single text string or list of texts.
            params: Dictionary of prediction parameters:
                - return_activations (bool, required): Extract hidden activations.
                - return_logits (bool, required): Return raw logits.
                - batch_size (int, required): Batch size for processing.

        Returns:
            Dictionary containing:
                - predictions (List[str]): Sentiment labels ('positive'/'negative').
                - probabilities (List[float]): Confidence scores (max probability).
                - logits (Optional[List[List[float]]]): Raw logits if requested.
                - activations (Optional[List[torch.Tensor]]): Hidden states if requested.

                    Each tensor has shape [num_samples, hidden_dim] for each layer.
        """
        self._validate_params(params)

        assert self.model is not None, "Model must be initialized"
        assert self.device is not None, "Device must be initialized"

        # Extract parameters
        batch_size = params["batch_size"]
        return_logits = params["return_logits"]
        return_activations = params["return_activations"]

        start = time.time()

        # Normalize input
        if isinstance(input_data, str):
            input_data = [input_data]

        all_predictions: list[int] = []
        all_probabilities: list[list[float]] = []
        all_logits: list[list[float]] | None = [] if return_logits else None
        activation_matrix: list[torch.Tensor] | None = None

        # Process in batches
        for i in range(0, len(input_data), batch_size):
            batch_inputs = input_data[i : i + batch_size]
            tokenized_inputs = self._tokenize_inputs(batch_inputs)

            with _inference_context():
                outputs = self.model(
                    **tokenized_inputs,
                    output_hidden_states=False,
                    output_attentions=False,
                    return_dict=True,
                )
                logits = outputs.logits.cpu()
                probabilities = torch.softmax(logits, dim=1)
                predictions = torch.argmax(logits, dim=1).tolist()

                hidden_states = (
                    self._extract_hidden_states(tokenized_inputs) if return_activations else None
                )

            all_predictions.extend(predictions)
            all_probabilities.extend(probabilities.tolist())

            if return_logits and all_logits is not None:
                all_logits.extend(logits.tolist())

            # Store activations if requested
            if return_activations:
                assert hidden_states is not None

                # Move activations to CPU before returning/pickling them.
                current_activations = [layer[:, 0, :].detach().cpu() for layer in hidden_states]

                if activation_matrix is not None:
                    activation_matrix = [
                        torch.cat(
                            [activation_matrix[layer_index], current_activations[layer_index]],
                            dim=0,
                        )
                        for layer_index in range(len(activation_matrix))
                    ]
                else:
                    activation_matrix = current_activations

        # Apply label mapping
        label_mapping = self._get_label_mapping()
        all_predictions = [label_mapping[pred] for pred in all_predictions]
        all_probabilities_max = [max(prob) for prob in all_probabilities]

        end = time.time()
        activation_msg = " with activations" if return_activations else ""
        logger.debug(
            f"Prediction{activation_msg}: {end - start:.2f}s for "
            f"{len(input_data)} inputs on {self.device}"
        )

        return {
            "predictions": all_predictions,
            "probabilities": all_probabilities_max,
            "logits": all_logits,
            "activations": activation_matrix,
        }

    def evaluate(
        self,
        X_test: list[str],
        y_true: list[str],
        params: dict[str, Any],
    ) -> dict[str, float]:
        """
        Evaluate model performance on test data.

        Uses scikit-learn metrics to compute accuracy, precision, recall, and F1-score.

        Args:
            X_test: Test input texts.
            y_true: True labels for test data.
            params: Prediction parameters including:
                - batch_size (int): Batch size for prediction. Default: 64.
                - average (str): Averaging method for metrics. Default: 'weighted'.

        Returns:
            Dictionary of evaluation metrics:
                - accuracy: Overall accuracy score.
                - precision: Precision score.
                - recall: Recall score.
                - fscore: F1 score.

        Raises:
            ValueError: If params is None.
        """
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support

        if params is None:
            raise ValueError(
                "The 'params' argument is required for evaluation. "
                "Please provide prediction parameters."
            )

        # Get predictions
        prediction_params = {
            "return_activations": False,
            "return_logits": False,
            "batch_size": params.get("batch_size", 64),
        }
        result = self.predict(X_test, prediction_params)
        y_pred = result["predictions"]

        # Calculate metrics
        acc = accuracy_score(y_true, y_pred)
        precision, recall, fscore, _ = precision_recall_fscore_support(
            y_true, y_pred, average=params.get("average", "weighted"), zero_division=0
        )

        # Convert numpy/sklearn types to Python float for type consistency
        return {
            "accuracy": float(acc),
            "precision": float(precision),
            "recall": float(recall),
            "fscore": float(fscore),
        }

    def setup(
        self,
        datasets: dict[str, dict[str, dict[str, list[str]] | None]] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, float] | None:
        """
        Load the pre-trained DistilBERT model and optionally evaluate on test data.

        Args:
            datasets: Optional dictionary containing test data:
                {
                    'test_data': {'input': {'col': List[str]} or None, 'labels': {'col': List[str]} or None}
                }
            params: Optional parameters:
                - evaluate (bool): Whether to run evaluation. Default: False.
                - batch_size (int): Batch size for prediction. Default: 64.
                - average (str): Averaging method for metrics. Default: 'weighted'.

        Returns:
            Optional[Dict[str, float]]: Evaluation metrics if evaluated, None otherwise.
        """
        params = params or {}
        datasets = datasets or {}

        # Load pre-trained model from HuggingFace
        self.load()

        should_evaluate = params.get("evaluate", False)

        if not should_evaluate:
            logger.info("Model loaded successfully without evaluation")
            return None

        # Check if test data exists
        test_data = datasets.get("test_data", {})
        test_inputs_raw = test_data.get("input")
        test_labels_raw = test_data.get("labels")
        test_inputs = list(test_inputs_raw.values())[0] if test_inputs_raw else None
        test_labels = list(test_labels_raw.values())[0] if test_labels_raw else None

        if test_inputs is None or test_labels is None:
            logger.warning("'evaluate' is True but no test data provided. Skipping evaluation.")
            return None

        # Evaluate on test data
        logger.info(f"Evaluating on test data ({len(test_inputs)} samples)...")
        metrics = self.evaluate(test_inputs, test_labels, params=params)

        logger.info(f"Evaluation complete. Metrics: {metrics}")
        return metrics

    def _validate_params(self, params: dict[str, Any] | None) -> None:
        """
        Validate that required prediction parameters are present.

        Args:
            params: Parameter dictionary to validate.

        Raises:
            ValueError: If params is None or missing required parameters.
        """
        if params is None:
            raise ValueError(
                "The 'params' argument is required and cannot be None. "
                "Please provide a dictionary with prediction parameters."
            )

        required_params = ["return_activations", "return_logits"]
        missing_params = [p for p in required_params if p not in params]

        if missing_params:
            raise ValueError(
                f"Missing required parameters: {missing_params}. "
                f"The 'params' dictionary must include: {required_params}"
            )
