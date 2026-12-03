"""Interfaces for mutations applied to resources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from vexeed.interfaces.resource import Resource
from vexeed.strategies.resources.columnar import ColumnarResource
from vexeed.utils.strict_model import StrictSpec


class Mutation(ABC):
    """Base class for describing different mutations."""

    mutation_type = None
    MUTATION_WORK_TYPE = "thread"
    number_of_failed_mutations = 0

    def __init__(self, spec: Any = None, mlflow_logger: Any = None) -> None:
        """Initialises shared mutation bookkeeping.

        Args:
            spec (Any): The mutation's own Pydantic ``Spec`` instance (if any). Its
                full configuration is captured so every failure record can be traced
                back to the exact settings that produced it.
            mlflow_logger (Any): Optional ``MLFlowLogger`` instance. When provided,
                failure records are persisted immediately (surviving a crash);
                otherwise they are only kept in memory and flushed defensively at
                the end of the run.
        """
        self.mutation_checker = None
        self._mlflow_logger = mlflow_logger
        # Full mutation configuration (model, temperature, prompt, weight, style,
        # type, ...), attached to every failure record for full traceability.
        self._spec_dict: dict[str, Any] = (
            spec.model_dump(mode="json") if isinstance(spec, StrictSpec) else {}
        )
        # Fallback storage used only when no mlflow_logger is available at
        # construction time; flushed defensively by
        # MLFlowLogger._log_failed_mutations_to_mlflow at the end of the run.
        self.failed_mutation_records: list[dict[str, Any]] = []

    @abstractmethod
    def mutate(self, inp: Resource, random_seed: int, org_label: str | None = None) -> Resource:
        """Defines how the mutation will be performed.

        Args:
            inp (Resource): The object that will be mutated.
            random_seed (int): Seed to control randomness for the specific mutation.
            org_label (Optional[str]): Original label or any additional data required
                for mutation. Defaults to None.

        Returns:
            Resource: Either the mutated object, or a tuple containing a callable
                function and its inputs.
        """

    @abstractmethod
    def __str__(self) -> str:
        """Provides a string representation of the mutation.

        Returns:
            str: A description of the mutation.
        """

    def register_failed_mutation(self, details: dict[str, Any] | None = None) -> None:
        """Increments the failed-mutation counter and records full failure detail.

        The resulting record always contains this mutation's full configured
        settings (so it's self-contained and traceable) merged with whatever
        context is available at the point of failure (reason, full original text,
        LLM prompt/response/echoed sentences, ...).

        Callers should provide two complementary fields in ``details``:

        - ``error_type``: a short, stable category (e.g. ``"timeout"``,
          ``"reconstruction_failed"``, ``"empty_mutated_sentence"``) that stays
          identical across records that failed for the same underlying reason,
          even though the rest of the record's free-text fields (the full
          original text, an echoed LLM sentence, a raw LLM response, ...) differ
          per seed. UI code (e.g. the Streamlit failed-mutations view) should
          group/filter on this field rather than on ``reason``.
        - ``reason``: the full, human-readable error message. May embed
          per-record dynamic content and is therefore not stable for grouping.

        Args:
            details (dict | None): Arbitrary context describing the failure.
                Defaults to None.
        """
        self.number_of_failed_mutations += 1
        record: dict[str, Any] = {
            "mutation": str(self),
            "mutation_settings": getattr(self, "_spec_dict", {}),
        }
        record.update(details or {})
        # Defensive default so any failure site that forgets to classify itself
        # still produces a groupable record instead of a missing field downstream.
        record.setdefault("error_type", "unknown")

        mlflow_logger = getattr(self, "_mlflow_logger", None)
        if mlflow_logger is not None:
            # Persist immediately (JSON Lines) so full detail survives even if the
            # process crashes before the run's finalize() step runs.
            mlflow_logger.store_mutation_error(record)
        else:
            if not hasattr(self, "failed_mutation_records"):
                self.failed_mutation_records = []
            self.failed_mutation_records.append(record)


class TextMutation(Mutation, ABC):
    """Abstract base class for mutations that operate on text resources."""

    @abstractmethod
    def mutate(
        self, inp: ColumnarResource, random_seed: int, org_label: str | None = None
    ) -> ColumnarResource:
        """Mutates a :class:`TextResource` and returns a new one.

        Args:
            inp (TextResource): The text resource to mutate.
            random_seed (int): Seed to control randomness for the specific mutation.
            org_label (Optional[str]): Original label or any additional data
                required for mutation. Defaults to None.

        Returns:
            TextResource: The mutated text resource.
        """
