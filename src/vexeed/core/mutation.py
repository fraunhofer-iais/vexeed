"""Mutation engine and identity backup mutation.

Provides the default ``probability_based`` mutation engine, which samples
one mutation per batch element according to configured weights, and can
execute either sequentially or in parallel across the batch. Also provides
``IdentityBackupMutation``, a no-op mutation used as a fallback whenever a
real mutation fails or is reversed by a mutation checker.
"""

from __future__ import annotations

import concurrent.futures
import logging
import random
from typing import Annotated, Any, Literal, cast

import numpy as np
from pydantic import ConfigDict, Field

import vexeed.registry as registry
from vexeed.infrastructure.genai_client import GenAIClient
from vexeed.interfaces.mutation import Mutation
from vexeed.interfaces.resource import Resource
from vexeed.registry import mutation as mutation_registry
from vexeed.utils.custom_exceptions import ConfigurationError
from vexeed.utils.mlflow_logger import MLFlowLogger
from vexeed.utils.strict_model import StrictSpec

logger = logging.getLogger(__name__)

# Convenience alias for the tagged union of all registered mutation specs.
MutationSpecUnion = Annotated[Any, mutation_registry.union]


class ProbBasedMutationEngine:
    """Probability-weighted mutation engine.

    Iterates over the modality-grouped mutation list defined in the config,
    instantiates each concrete mutation via the mutation registry, and
    samples per-element mutations according to the per-mutation ``weight``
    field. Supports both sequential and thread-parallelised execution.
    """

    class Spec(StrictSpec):
        """Specification for the probability-based mutation engine."""

        model_config = ConfigDict(defer_build=True)

        style: Literal["probability_based"] = Field(
            description="Discriminator that selects the probability-based mutation engine."
        )
        parallelize: bool = Field(
            default=False,
            description="Whether to parallelise mutation execution across batch elements.",
        )
        mutations: list[Annotated[StrictSpec, registry.mutation.union]] = Field(
            default_factory=list,
            description="Mutation specs applied under the campaign-wide modality.",
        )
        genai_client: GenAIClient.Spec | None = None

    def __init__(
        self,
        spec: ProbBasedMutationEngine.Spec,
        mlflow_logger: MLFlowLogger,
        random_seed: int,
        genai_client: GenAIClient | None,
    ) -> None:
        """Initialises the ProbBasedMutationEngine.

        Args:
            spec (ProbBasedMutationEngine.Spec): The specifications containing the
                different mutations and their probabilities.
            mlflow_logger (MLFlowLogger): The logger instance.
            random_seed (int): The seed to control randomness.
            genai_client (GenAIClient | None): The GenAI client used for LLM-based
                mutations, or None if not required.

        Raises:
            ConfigurationError: If an unknown mutation modality or type is
                encountered, or if no mutations are configured.
        """
        self.mlflow_logger = mlflow_logger
        self.random_seed = random_seed
        self.parallel_rng = np.random.default_rng(self.random_seed)
        random.seed(random_seed)  # for sequential mutation
        self.parallelize = spec.parallelize

        # Flatten the modality-grouped config into two aligned lists:
        # one of mutation instances and one of their sampling weights.
        self.mutations: list[Mutation] = []
        self.mut_weights: list[float] = []

        # `mutations` is now a flat list of mutation specs (modality is a
        # campaign-wide value, so there are no per-group buckets anymore).
        self.mutations: list[Mutation] = []
        self.mut_weights: list[float] = []

        # Instantiate each configured mutation via the registry and keep its
        # configured weight aligned by index for weighted random.choices().
        for mutation_type_spec in spec.mutations:
            mutation = mutation_registry.create(
                mutation_type_spec,
                genai_client=genai_client,
                mlflow_logger=mlflow_logger,
            )
            self.mutations.append(mutation)
            self.mut_weights.append(float(mutation_type_spec.weight))

        if not self.mutations:
            raise ConfigurationError("No mutations were configured.")

    def mutate_batch(self, seed_batch: np.ndarray) -> np.ndarray:
        """Mutates a batch according to the defined probabilities and returns a new batch.

        Dispatches to the parallel or sequential implementation depending on
        ``self.parallelize``.

        Args:
            seed_batch (np.ndarray): The batch of seed inputs to be mutated.
                Shape: (numberBatches, poolBatchSize), dtype: object.

        Returns:
            np.ndarray: The mutated batch.
                Shape: (numberBatches, poolBatchSize), dtype: object.
        """
        if self.parallelize:
            return self._mutate_batch_parallel(seed_batch=seed_batch)
        return self._mutate_batch_sequential(seed_batch=seed_batch)

    def _mutate_batch_parallel(self, seed_batch: np.ndarray) -> np.ndarray:
        """Mutates a batch by applying mutations with the given probabilities in parallel.

        Uses threads to parallelise the execution across the batch. Each
        element gets its own deterministic random seed (drawn from
        ``self.parallel_rng``) and its own randomly-sampled mutation. Waits
        for all mutations to complete; any mutation that raises (including a
        timeout enforced by the GenAI client itself) falls back to a
        ``None`` result, which ``mutate_indirectly`` then turns into an
        identity backup mutation.

        Args:
            seed_batch (np.ndarray): The batch to be mutated.
                Shape: (numberBatches, poolBatchSize), dtype: object.

        Returns:
            np.ndarray: The mutated batch.
                Shape: (numberBatches, poolBatchSize), dtype: object.
        """
        # Copies
        inputs_to_mutate = np.empty_like(seed_batch)
        mutations = np.empty_like(seed_batch)
        mutated_inputs = np.full(seed_batch.shape, fill_value=None, dtype=object)

        # Controlled randomness in parallelized threads
        random_seeds = self.parallel_rng.integers(low=1, high=101, size=seed_batch.shape)

        # Prepare the mutations and inputs
        for ind, _ in np.ndenumerate(seed_batch):
            inputs_to_mutate[ind] = seed_batch[ind].get_resource_from_history(0)
            mutations[ind] = random.choices(self.mutations, weights=self.mut_weights)[0]

        # Threads and Processes
        thread_executor = concurrent.futures.ThreadPoolExecutor()
        futures: dict[concurrent.futures.Future, tuple[int, ...]] = {}

        # Submit each element's mutation as a thread task (only "thread"
        # work type is currently supported; CPU-bound "process" mutations
        # would need separate handling).
        for ind, value_to_mutate in np.ndenumerate(inputs_to_mutate):
            selected_mutation = mutations[ind]
            # Split into CPU and IO bound tasks
            if selected_mutation.MUTATION_WORK_TYPE == "thread":
                future = thread_executor.submit(
                    selected_mutation.mutate, value_to_mutate, random_seeds[ind]
                )
            else:
                raise RuntimeError(
                    "You are trying to distribute the computation of mutations into "
                    "Threads and processes. But this is not configured yet."
                )
            futures[future] = ind

        # Wait for every mutation to finish. There is no outer watchdog here
        # anymore: per-request timeouts are enforced by GenAIClient itself
        # (via mutation_timeout), so any hanging LLM call already raises on
        # its own within that bound.
        done, _ = concurrent.futures.wait(futures)
        for future in done:
            ind = futures[future]
            try:
                mutated_inputs[ind] = future.result()
            except Exception as e:
                # Log a truncated preview of the failing input for debugging,
                # then leave mutated_inputs[ind] as None (→ identity backup).
                seed = random_seeds[ind]
                input_resource = cast(Resource, inputs_to_mutate[ind])
                input_value = input_resource.value
                input_len = len(input_value) if isinstance(input_value, str) else "N/A"
                input_preview = (
                    (input_value[:200] + "...")
                    if isinstance(input_value, str) and len(input_value) > 200
                    else str(input_value)[:200]
                )
                logger.error(
                    f"Mutation failed at index {ind} | "
                    f"Seed: {seed} | "
                    f"Input length: {input_len} chars | "
                    f"Input preview: '{input_preview}' | "
                    f"Error: {e} \n",
                )
                mutated_inputs[ind] = None

        thread_executor.shutdown(wait=False)

        # Assemble the new batch: each seed produces a child via
        # mutate_indirectly, which handles the None (failed) case
        # by applying an identity backup mutation internally.
        new_batch = np.empty_like(seed_batch)
        for ind, mutated_resource in np.ndenumerate(mutated_inputs):
            new_batch[ind] = seed_batch[ind].mutate_indirectly(mutations[ind], mutated_resource)
        return new_batch

    def _mutate_batch_sequential(self, seed_batch: np.ndarray) -> np.ndarray:
        """Mutates a batch by applying mutations with the given probabilities sequentially.

        For each element, randomly samples a mutation (weighted by
        ``self.mut_weights``) and applies it directly via ``seed.mutate``,
        which internally handles failures with its own backup mutation.

        Args:
            seed_batch (np.ndarray): The batch to be mutated.
                Shape: (numberBatches, poolBatchSize), dtype: object.

        Returns:
            np.ndarray: The mutated batch.
                Shape: (numberBatches, poolBatchSize), dtype: object.
        """
        new_batch = np.empty_like(seed_batch)
        # Prepare the mutatations and inputs
        for ind, seed in np.ndenumerate(seed_batch):
            random_selected_mutation = random.choices(self.mutations, weights=self.mut_weights)[0]
            random_seed = int(self.parallel_rng.integers(low=1, high=101))
            new_batch[ind] = seed.mutate(
                mutation_type=random_selected_mutation,
                random_seed=random_seed,
            )
        return new_batch


class IdentityBackupMutation(Mutation):
    """No-op mutation used as a backup when another mutation fails or is reversed.

    Not registered with the mutation registry since it is only ever created
    internally (e.g. by ``FuzzingSeed`` or the mutation engine above), never
    selected via configuration.
    """

    def __init__(self, reason: str) -> None:
        """Initialises the IdentityBackupMutation.

        Args:
            reason (str): A short description of why this backup mutation was applied.
        """
        self._reason = reason

    def __str__(self) -> str:
        """Returns a human-readable label including the reason for the backup.

        Returns:
            str: A string of the form ``IdentityBackupMutation-{reason}``.
        """
        return f"IdentityBackupMutation-{self._reason}"

    def mutate(self, inp: Resource, random_seed: int, org_label: str | None = None) -> Resource:
        """Applies an identity mutation, returning the input unchanged.

        Args:
            inp (Resource): The resource to be passed through unchanged.
            random_seed (int): Seed to control randomness (unused by this mutation).
            org_label (Optional[str]): Original label (unused by this mutation).
                Defaults to None.

        Returns:
            Resource: The unmodified input resource.
        """
        return inp
