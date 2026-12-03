"""Over-mutation termination criterion."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from vexeed.interfaces.termination import TerminationCriterion
from vexeed.registry import termination
from vexeed.utils.strict_model import StrictSpec

if TYPE_CHECKING:
    from vexeed.core.pool import SeedPool

logger = logging.getLogger(__name__)


@termination.register("over_mutation_termination")
class OverMutationTermination(TerminationCriterion):
    """Terminates when every selectable seed in the pool has exceeded the
    maximum mutation limit.

    The per-seed mutation cap (``max_mutations_per_seed``) is defined on the
    fitness function.  When all pool slots are marked over-mutated by
    ``filter_overmutated_batches()``, no slot retains non-zero selection
    probability.  This criterion detects that state and stops the campaign.

    Replaces the inline ``seedpool.all_seeds_overmutated()`` break that was
    previously embedded directly in the fuzzing loop body.
    """

    class Spec(StrictSpec):
        """Termination criterion that fires when every seed in the pool has
        exceeded the maximum mutation limit.
        """

        style: Literal["over_mutation_termination"] = Field(
            description="Discriminator that selects over-mutation-based termination."
        )
        max_mutations_per_seed: int = Field(
            description=(
                "Maximum number of times a single seed may be mutated before it is "
                "considered over-mutated and excluded from selection."
            ),
            gt=0,
        )

    def __init__(self, spec: Spec, seedpool: SeedPool) -> None:
        """Initialises an OverMutationTermination instance.

        Args:
            spec (Spec): The specification containing ``max_mutations_per_seed``.
            seedpool (SeedPool): Reference to the live seed pool whose
                ``all_seeds_overmutated()`` method is called each iteration.
        """
        self._seedpool = seedpool
        # Propagate the threshold to the fitness function so that
        # filter_overmutated_batches() can mark slots as NaN
        self._seedpool.max_mutations_per_seed = spec.max_mutations_per_seed

    def _validate_termination_criterion(self, rel_values: list[int]) -> bool:
        """Returns True when every seed in the pool is over-mutated.

        Args:
            rel_values (List[int]): Single-element list where ``1`` means all
                seeds are over-mutated.

        Returns:
            bool: True if all seeds are over-mutated, False otherwise.
        """
        is_overmutated = bool(rel_values[0])
        if is_overmutated:
            logger.info(
                "Stopping campaign: all seeds in pool have exceeded the "
                "maximum mutation limit (%s).",
                self._seedpool.max_mutations_per_seed,
            )
        return is_overmutated

    def _get_relevant_values(self, obj) -> list[int]:
        """Queries the seed pool to check if all seeds are over-mutated.

        Args:
            obj (CurrentInformation): Not directly used; the pool reference
                is queried instead.

        Returns:
            List[int]: Single-element list: ``[1]`` if all over-mutated,
                ``[0]`` otherwise.
        """
        return [int(self._seedpool.all_seeds_overmutated())]
