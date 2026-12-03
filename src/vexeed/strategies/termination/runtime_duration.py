"""Runtime-duration termination criterion."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from vexeed.interfaces.termination import TerminationCriterion
from vexeed.registry import termination
from vexeed.utils.strict_model import StrictSpec

if TYPE_CHECKING:
    from vexeed.core.pool import SeedPool


@termination.register("runtime_duration_termination")
class RuntimeDurationTermination(TerminationCriterion):
    """Termination criterion that checks if the runtime has exceeded a preset time limit."""

    class Spec(StrictSpec):
        """Termination criterion based on a maximum runtime duration."""

        style: Literal["runtime_duration_termination"] = Field(
            description="Discriminator that selects runtime-duration-based termination."
        )
        max_runtime_min: int = Field(description="Maximum allowed runtime in minutes.", ge=1)

    def __init__(self, spec: Spec, seedpool: SeedPool) -> None:
        """Initialises a RuntimeDurationTermination instance.

        Sets the maximum runtime in seconds based on the specification.

        Args:
            spec (Spec): The specification containing ``max_runtime_min`` (in minutes).
            seedpool (SeedPool): The campaign's seed pool (unused by this criterion).
        """
        self.max_runtime = spec.max_runtime_min * 60  # Convert minutes to seconds
        self._start_time = time.time()

    def _validate_termination_criterion(self, rel_values: list[float]) -> bool:
        """Checks if the elapsed time has reached or exceeded the maximum runtime.

        Args:
            rel_values (List[float]): A list containing a single float representing
                the current wall-clock time in seconds.

        Returns:
            bool: True if ``(current_time - start_time) >= max_runtime``,
                False otherwise.
        """
        assert len(rel_values) == 1
        return (rel_values[0] - self._start_time) >= self.max_runtime

    def _get_relevant_values(self, obj) -> list[float]:
        """Extracts the current wall-clock time to compare against the allowed duration.

        Args:
            obj (CurrentInformation): The current state information (not directly used,
                included to conform to the interface).

        Returns:
            List[float]: A list containing a single float representing the current
                system time in seconds.
        """
        return [time.time()]
