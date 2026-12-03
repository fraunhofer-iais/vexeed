"""SentenceTransformers embedding backend."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field
from sentence_transformers import SentenceTransformer

import vexeed.registry as registry
from vexeed.interfaces.embedding import EmbeddingBackend, EmbeddingBackendSpec


@registry.embedding.register("SentenceTransformers")
class SentenceTransformersEmbedding(EmbeddingBackend):
    """Embedding backend powered by the SentenceTransformers library."""

    class Spec(EmbeddingBackendSpec):
        """Specification for the SentenceTransformers embedding backend."""

        backend: Literal["SentenceTransformers"]
        pretrained_model: str = Field(
            default="all-MiniLM-L6-v2",
            description="Name of the pretrained SentenceTransformers model.",
        )
        batch_size: int = Field(gt=0, description="Number of sentences processed per batch.")

    def __init__(self, spec: SentenceTransformersEmbedding.Spec) -> None:
        """Initialises the backend and loads the model (GPU if available, else CPU).

        Args:
            spec (Spec): Configuration specifying the pretrained model and batch size.
        """
        self.spec = spec
        self.model = SentenceTransformer(
            spec.pretrained_model,
            device=None,  # sentence-transformers picks CUDA when available, else CPU
            cache_folder="cache/embeddings",
        )

    @property
    def model_id(self) -> str:
        """Returns a unique identifier combining backend and model name.

        Returns:
            str: Identifier in the form ``"<backend>|<pretrained_model>"``.
        """
        return f"{self.spec.backend}|{self.spec.pretrained_model}"

    def encode(self, inputs: list[Any], show_progress: bool = False) -> np.ndarray:
        """Encodes texts using the configured SentenceTransformers model.

        Args:
            inputs (List[Any]): List of text strings to encode.
            show_progress (bool): Whether to show a tqdm progress bar. Defaults to False.

        Returns:
            np.ndarray: Embedding matrix of shape ``(n_inputs, embedding_dim)``.
        """
        return self.model.encode(
            inputs,
            batch_size=self.spec.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            convert_to_tensor=False,
        )
