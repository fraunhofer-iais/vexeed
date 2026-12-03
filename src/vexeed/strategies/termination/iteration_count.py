"""Iteration-count termination criterion."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import Field

from vexeed.interfaces.termination import TerminationCriterion
from vexeed.registry import termination
from vexeed.utils.strict_model import StrictSpec

if TYPE_CHECKING:
    from vexeed.core.pool import SeedPool


@termination.register("iteration_count_termination")
class IterationCountTermination(TerminationCriterion):
    """Termination criterion that checks if a maximum number of iterations has been reached."""

    class Spec(StrictSpec):
        """Termination criterion based on a maximum number of iterations."""

        style: Literal["iteration_count_termination"] = Field(
            description="Discriminator that selects iteration-count-based termination."
        )
        max_iterations: int = Field(
            description="Maximum number of fuzzing iterations to execute.", ge=1
        )

    def __init__(self, spec: Spec, seedpool: SeedPool) -> None:
        """Initialises an IterationCountTermination instance.

        Args:
            spec (Spec): The specification containing ``max_iterations``.
            seedpool (SeedPool): The campaign's seed pool (unused by this criterion).
        """
        self.max_iterations = spec.max_iterations

    def _validate_termination_criterion(self, rel_values: list[int]) -> bool:
        """Checks if the iteration count has reached or exceeded the maximum.

        Args:
            rel_values (List[int]): A list containing a single integer representing
                the current iteration count.

        Returns:
            bool: True if the current iteration count is >= ``max_iterations``,
                False otherwise.
        """
        assert len(rel_values) == 1
        return rel_values[0] >= self.max_iterations

    def _get_relevant_values(self, obj) -> list[int]:
        """Extracts the current iteration number to compare against the maximum.

        Args:
            obj (CurrentInformation): The current state information containing the
                current iteration count.

        Returns:
            List[int]: A list with a single integer representing the current iteration.
        """
        return [obj.current_iteration_number]
