"""Interface and base spec for embedding backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from pydantic import Field

from vexeed.utils.strict_model import StrictSpec


class EmbeddingBackendSpec(StrictSpec):
    """Base fields shared by all embedding backend spec variants.

    Used as the ``Annotated`` base type so Pylance can resolve common
    attributes like ``backend`` and ``batch_size``.
    """

    backend: str
    batch_size: int = Field(gt=0, description="Number of inputs processed per batch.")


class EmbeddingBackend(ABC):
    """Abstract base class for embedding backends.

    Concrete implementations must be registered with ``registry.embedding``
    and must accept ``(spec,)`` as their constructor signature.
    """

    @property
    @abstractmethod
    def model_id(self) -> str:
        """A stable, unique identifier for this backend + model configuration.

        Used as a component of cache keys so that different models or backends
        produce distinct cache entries.

        Returns:
            str: A unique string (e.g. ``"SentenceTransformers|all-MiniLM-L6-v2"``).
        """

    @abstractmethod
    def encode(self, inputs: list[Any], show_progress: bool = False) -> np.ndarray:
        """Encodes inputs into dense vector embeddings.

        Implementations use the batch size configured in their own spec
        and do not accept it as a runtime parameter.

        Args:
            inputs (List[Any]): Input values to embed.
            show_progress (bool): Whether to display a progress bar. Defaults to False.

        Returns:
            np.ndarray: Embedding matrix of shape ``(n_inputs, embedding_dim)``.
        """
