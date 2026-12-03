"""Pool-diversity termination criterion."""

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


@termination.register("pool_diversity_termination")
class PoolDiversityTermination(TerminationCriterion):
    """Terminates when distinct original seeds in the pool drop below a threshold.

    Queries the live seed pool via ``SeedPool.get_diversity_count()`` each
    iteration and fires when the result falls below the configured minimum.

    Replaces the inline ``seedpool.is_viable()`` check that was previously
    embedded directly in the fuzzing loop body.
    """

    class Spec(StrictSpec):
        """Termination criterion based on seed-pool diversity.

        Fires when the number of distinct original seeds still present in
        the pool drops below ``min_original_seeds_in_pool``.  This prevents
        the campaign from continuing when the pool has lost too much genetic
        diversity and further mutations are unlikely to explore new behaviour.
        """

        style: Literal["pool_diversity_termination"] = Field(
            description="Discriminator that selects pool-diversity-based termination."
        )
        min_original_seeds_in_pool: int = Field(
            description=(
                "Minimum number of distinct original seeds that must remain in the pool. "
                "The campaign terminates when diversity drops below this threshold."
            ),
            gt=0,
        )

    def __init__(self, spec: Spec, seedpool: SeedPool) -> None:
        """Initialises a PoolDiversityTermination instance.

        Args:
            spec (Spec): The specification containing
                ``min_original_seeds_in_pool``.
            seedpool (SeedPool): Reference to the live seed pool whose
                diversity is monitored throughout the campaign.
        """
        self.min_original_seeds: int = spec.min_original_seeds_in_pool
        self._seedpool = seedpool

    def _validate_termination_criterion(self, rel_values: list[int]) -> bool:
        """Returns True when pool diversity is below the configured minimum.

        Args:
            rel_values (List[int]): Single-element list containing the current
                count of distinct original seeds in the pool.

        Returns:
            bool: True if diversity is strictly below ``min_original_seeds``.
        """
        nr_diverse = rel_values[0]
        if nr_diverse < self.min_original_seeds:
            logger.info(
                "Stopping campaign: distinct original seeds in pool (%d) "
                "dropped below minimum threshold (%d).",
                nr_diverse,
                self.min_original_seeds,
            )
            return True
        return False

    def _get_relevant_values(self, obj) -> list[int]:
        """Queries the seed pool for the current diversity count.

        Args:
            obj (CurrentInformation): Not directly used; the pool reference
                is queried instead.

        Returns:
            List[int]: Single-element list with the distinct original seed count.
        """
        return [self._seedpool.get_diversity_count()]
