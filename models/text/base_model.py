"""
Abstract base class for machine learning models with MLflow integration.

This module provides a standardized interface for models used in fuzzing campaigns.
Users need to implement only 3 core methods:
    1. setup() - Initialize model (load/train/evaluate)
    2. predict() - Generate predictions
    3. get_signature() - Return MLflow signature

Warning: Implemented model file MUST include only one class. in order to have
    more classes, you can add them to another file and put it as a local dependency
    inside the config.
"""

from abc import ABC, abstractmethod
from typing import Any

from mlflow.models.signature import ModelSignature


class BaseModel(ABC):
    """Abstract base class for ML models with MLflow integration."""

    @abstractmethod
    def setup(
        self,
        datasets: dict[str, dict[str, list[str] | None]] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, float] | None:
        """
        Initialize and prepare the model for use.

        This is the main setup method that handles:
        - Loading pre-trained weights
        - Optional: Training the model
        - Optional: Evaluating on provided datasets

        After this method completes, the model must be ready for prediction
        and serialization (pickling).

        Args:
            datasets: Optional dictionary containing train/validation/test data:
                {
                    'train_data': {'input': List[str] or None, 'labels': List[str] or None},
                    'validation_data': {'input': List[str] or None, 'labels': List[str] or None},
                    'test_data': {'input': List[str] or None, 'labels': List[str] or None}
                }
            params: Optional parameters for setup/training/evaluation

        Returns:
            Optional[Dict[str, float]]: Evaluation metrics if evaluation was performed,
                                        None otherwise.

        Raises:
            NotImplementedError: If not implemented by child class.
        """
        raise NotImplementedError()

    @abstractmethod
    def predict(self, input_data: str | list[str], params: dict[str, Any]) -> dict[str, Any]:
        """
        Generate predictions for input data.

        This is the main inference method called during fuzzing campaigns.

        Args:
            input_data: Single text string or list of input texts.
            params: Dictionary of prediction parameters. Must include:
                - return_activations (bool): Whether to return activation values.
                - return_logits (bool): Whether to return raw logits.
                - batch_size (int): Batch size for processing.

                Additional model-specific parameters can be included.

        Returns:
            Dictionary containing:
                - predictions (List[str]): Predicted labels/classes.
                - probabilities (List[float]): Confidence scores for predictions.
                - logits (Optional[List[List[float]]]): Raw logits if requested.
                - activations (Optional[Any]): Hidden layer activations if requested.

        Raises:
            ValueError: If params is None or missing required parameters.
            NotImplementedError: If not implemented by child class.
        """
        raise NotImplementedError()

    @abstractmethod
    def get_signature(self) -> ModelSignature:
        """
        Return the MLflow model signature.

        The signature defines the expected input/output schema and parameters
        for MLflow model tracking and deployment. This is typically a static
        definition of your model's interface.

        Returns:
            ModelSignature: MLflow signature with input/output schemas and
                           parameter specifications.

        Raises:
            NotImplementedError: If not implemented by child class.
        """
        raise NotImplementedError()
