"""Interface for termination criteria of the fuzzing loop."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vexeed.core.iteration_state import FuzzingIterationState
    from vexeed.core.pool import SeedPool

logger = logging.getLogger(__name__)


class TerminationCriterion(ABC):
    """Base class that decides when to terminate the fuzzing loop."""

    @abstractmethod
    def __init__(self, spec, seedpool: SeedPool) -> None:
        """Constructs the termination criterion.

        Args:
            spec: Validated Pydantic configuration for this criterion.
            seedpool: The campaign's seed pool.
        """

    def check_termination(self, obj: FuzzingIterationState) -> bool:
        """Checks if the termination criterion has been met.

        Args:
            obj (FuzzingIterationState): The current state information used to evaluate
                termination.

        Returns:
            bool: True if the termination condition has been met, False otherwise.
        """
        rel_values = self._get_relevant_values(obj)
        return self._validate_termination_criterion(rel_values)

    @abstractmethod
    def _validate_termination_criterion(self, rel_values: list[float | int]) -> bool:
        """Validates whether the termination criterion is fulfilled.

        This is the core check that decides whether the fuzzing loop should stop.

        Args:
            rel_values (List[Union[float, int]]): The list of relevant numeric values
                extracted from current information.

        Returns:
            bool: True if the termination criterion is met (fuzzing should stop),
                False otherwise (fuzzing should continue).
        """

    @abstractmethod
    def _get_relevant_values(self, obj: FuzzingIterationState) -> list[float | int]:
        """Extracts relevant values from the current state needed to check termination.

        Args:
            obj (FuzzingIterationState): The current state information used to extract
                relevant values.

        Returns:
            List[Union[float, int]]: A list of numeric values required to evaluate the
                termination criterion.
        """
