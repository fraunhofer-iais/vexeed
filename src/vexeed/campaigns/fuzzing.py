"""Coverage-guided fuzzing campaign.

Runs a genetic-fuzzing style loop: each iteration selects one or more parent
batches from the seed pool (via a configurable seed-selection strategy),
mutates them, queries the model, updates coverage/fitness information,
checks the oracle for defects, and grows the seed pool with newly interesting
batches.

Unlike Best-of-N, Fuzzing:
- Uses a configurable (registry-driven) seed selection strategy.
- Uses a configurable, typically coverage-driven fitness function.
- Supports multiple termination criteria combined with OR logic.
- Writes mutated batches back into the seed pool (``add_to_pool``).
- Uses a configurable oracle.
"""

from __future__ import annotations

import time
import traceback
from cProfile import Profile
from tempfile import TemporaryDirectory
from typing import Annotated

import mlflow
import numpy as np
import tqdm
from pydantic import Field, model_validator

import vexeed.registry as registry
from vexeed.campaigns.base import Experiment
from vexeed.core.defectcorpus import DefectCorpus
from vexeed.core.iteration_state import FuzzingIterationState
from vexeed.core.mutation import ProbBasedMutationEngine
from vexeed.core.pool import SeedPool
from vexeed.core.seed import FuzzingSeed
from vexeed.infrastructure.genai_client import GenAIClient
from vexeed.infrastructure.model import Model
from vexeed.interfaces.coverage import BaseCoverageSpec
from vexeed.interfaces.seed_selection import SeedSelectionSpec
from vexeed.store.base import ModelStore, OCIStore
from vexeed.utils.custom_exceptions import ConfigurationError
from vexeed.utils.helper import get_seed_from_time
from vexeed.utils.logger import upload_logs_to_mlflow
from vexeed.utils.strict_model import StrictSpec


class ModelFuzzing(Experiment):
    """Runs a coverage-guided fuzzing campaign against a model.

    All major components (seed selection, fitness function, mutation
    strategy, oracle, coverage models, termination criteria) are
    config-driven and resolved via the strategy registries.
    """

    class Spec(StrictSpec):
        """Top-level specification for a fuzzing campaign."""

        model: Model.Spec
        logging: Experiment.LoggingSpec
        run_name: str | None = None
        analytics: bool = False
        track_mlflow_system_metrics: bool = False
        seed_selection_strategy: Annotated[SeedSelectionSpec, registry.seed_selection.union] = (
            Field(description="Selection strategy for choosing batches each iteration.")
        )
        fitness_function: Annotated[StrictSpec, registry.fitness.union] = Field(
            description="Fitness function for the genetic algorithm."
        )
        mutation_strategy: ProbBasedMutationEngine.Spec
        oracle: Annotated[StrictSpec, registry.oracle.union] = Field(
            description="Oracle for defect detection."
        )
        seed_pool: SeedPool.Spec
        random_seed: int = Field(default_factory=get_seed_from_time)
        profile_code: bool = False
        termination_criterion: list[Annotated[StrictSpec, registry.termination.union]] = Field(
            description="Termination criteria (OR logic)."
        )

        coverage_model: list[Annotated[BaseCoverageSpec, registry.coverage.union]] = Field(
            description="Coverage metrics to compute."
        )

        @model_validator(mode="after")
        def validate_at_least_one_termination(self):
            """Ensures the campaign has at least one way to stop."""
            if not self.termination_criterion:
                raise ValueError("At least one termination criterion must be provided.")
            return self

        @model_validator(mode="after")
        def validate_removal_capacity_covers_batches_per_iteration(self):
            """Ensures the pool always has enough replacement candidates each iteration.

            ``SeedPool.add_to_pool`` draws its replacement candidates from the
            ``nr_considered_for_removal`` weakest slots and then tries to insert
            up to ``seed_selection_strategy.nr_batches_per_it`` newly mutated
            batches into them:

                n_insertable = len(indices_to_update)   # <= nr_considered_for_removal
                new_batches = cur_batch[:n_insertable]   # silently truncated!
                self.pool[indices_to_update] = new_batches

            If ``nr_considered_for_removal`` is smaller than ``nr_batches_per_it``,
            the excess mutated batches are silently dropped every iteration: the
            model calls made for them (and any coverage/oracle info derived from
            them) are wasted, since they never get written into the pool. This
            check fails fast at config-validation time instead of letting it
            happen silently at runtime.
            """
            nr_batches_per_it = self.seed_selection_strategy.nr_batches_per_it
            nr_considered_for_removal = self.seed_pool.nr_considered_for_removal

            if nr_batches_per_it is not None and nr_considered_for_removal < nr_batches_per_it:
                raise ValueError(
                    "seed_pool.nr_considered_for_removal "
                    f"({nr_considered_for_removal}) must be >= "
                    "seed_selection_strategy.nr_batches_per_it "
                    f"({nr_batches_per_it}); otherwise SeedPool.add_to_pool() would "
                    "silently drop newly mutated batches each iteration instead of "
                    "inserting them into the pool."
                )
            return self

    experiment_name = "Fuzzing"

    def __init__(self, spec: ModelFuzzing.Spec) -> None:
        """Initialises stores/model handles and logs the campaign configuration.

        Args:
            spec (ModelFuzzing.Spec): Validated campaign specification.
        """
        super().__init__(spec.logging)
        self._spec = spec
        self._oci_store = OCIStore()
        self._model_store = ModelStore()
        self._model = Model(spec=spec.model)
        self.mlflow_logger.store_configuration(spec)

    def run(
        self,
        debug: bool = False,
        profile: Profile | None = None,
    ) -> None:
        """Runs the coverage-guided fuzzing loop.

        Args:
            debug: Flag to enable debug mode for the model container.
            profile: Optional cProfile.Profile object for performance profiling.
        """
        spec = self._spec
        run_success = False
        iteration_state = None
        termination_criteria: list = []

        try:
            with TemporaryDirectory() as temp_dir:
                # ---------- MODEL SETUP ----------
                try:
                    uuid = self._model.uuid
                    name = uuid.pop("name")
                    model_md = self._model_store.load(name, temp_dir, **uuid)
                except RuntimeError as e:
                    print(f"{self.__class__.__name__}.run() - Failed to load model: {e!s}")
                    raise

                self._model.metadata = model_md
                self._model.setup(temp_dir, debug)

                # ---------- SEED SELECTION STRATEGY ----------
                seed_selection_strategy = registry.seed_selection.create(
                    spec.seed_selection_strategy
                )

                # ---------- FITNESS FUNCTION ----------
                fitness_function = registry.fitness.create(spec.fitness_function)

                # ---------- COVERAGE MODEL ----------
                # Build (or reuse, via registry caching) each configured coverage
                # instance and group coverage_type aliases per instance.
                coverage_model = {}
                for cov_spec in spec.coverage_model:
                    cov_inst = registry.coverage.create(
                        cov_spec,
                        model=self._model,
                        data_store=self._data_store,
                        pool_batch_size=spec.seed_pool.pool_batch_size,
                        random_seed=spec.random_seed,
                    )
                    if cov_inst in coverage_model:
                        coverage_model[cov_inst].append(cov_spec.coverage_type)
                    else:
                        coverage_model[cov_inst] = [cov_spec.coverage_type]

                # ---------- GENAI CLIENT ----------
                _genai_spec = spec.mutation_strategy.genai_client
                _has_llm_mutation = any(
                    getattr(m, "type", None) == "LLM" for m in spec.mutation_strategy.mutations
                )
                if _has_llm_mutation and _genai_spec is None:
                    raise ConfigurationError(
                        "mutation_strategy.mutations contains an LLM-based mutation, "
                        "but no 'mutation_strategy.genai_client' was configured."
                    )
                if _has_llm_mutation:
                    assert isinstance(_genai_spec, GenAIClient.Spec)
                    genai_client = GenAIClient(spec=_genai_spec)
                    genai_client.verify_credentials()
                else:
                    genai_client = None

                # ---------- MUTATION STRATEGY ----------
                mutation_strategy = ProbBasedMutationEngine(
                    spec.mutation_strategy,
                    mlflow_logger=self.mlflow_logger,
                    random_seed=spec.random_seed,
                    genai_client=genai_client,
                )
                self.mlflow_logger.mutation_list = mutation_strategy.mutations

                # ---------- ORACLE ----------
                oracle = registry.oracle.create(spec.oracle)

                # ---------- SEED POOL ----------
                pool_batch_size = spec.seed_pool.pool_batch_size
                seedpool = SeedPool(
                    spec=spec.seed_pool,
                    fitness_function=fitness_function,
                    model=self._model,
                    data_store=self._data_store,
                    random_seed=spec.random_seed,
                    mlflow_logger=self.mlflow_logger,
                    model_prediction_parameters=spec.model.prediction_parameters,
                )

                # ---------- TERMINATION CRITERIA ----------
                # Multiple criteria are combined with OR logic in the main loop.
                for tc_spec in spec.termination_criterion:
                    termination_criteria.append(
                        registry.termination.create(tc_spec, seedpool=seedpool)
                    )

            # ---------- DEFECTCORPUS ----------
            # Stores seeds that trigger the oracle (i.e. detected defects).
            defectcorpus = DefectCorpus(
                initial_seeds=seedpool.initial_seeds,
                mlflow_logger=self.mlflow_logger,
                history_depth=seedpool.history_depth,
            )

            # ---------- CURRENT INFORMATION ----------
            iteration_state = FuzzingIterationState(
                spec=FuzzingIterationState.Spec(analytics=spec.analytics),
                coverage_model=coverage_model,
                pool=seedpool,
                mlflow_logger=self.mlflow_logger,
                model_prediction_parameters=spec.model.prediction_parameters,
            )

            # Prepare batched indices for pre-loop: group the initial pool batches
            # into chunks of `nr_batches_per_it` so the pre-loop presents them to
            # the model using the same batching granularity as the main loop.
            nr_batches_initially_in_pool = spec.seed_pool.initial_pool_size // pool_batch_size
            nr_batches_per_it = spec.seed_selection_strategy.nr_batches_per_it
            assert nr_batches_per_it is not None, (
                "seed_selection_strategy.nr_batches_per_it must be set for fuzzing campaigns"
            )
            batched_indexes = np.arange(nr_batches_initially_in_pool).reshape(
                nr_batches_initially_in_pool // nr_batches_per_it,
                nr_batches_per_it,
            )

            # ********** PRE-LOOP **********
            # Presents every unmutated initial seed batch to the model once, so
            # that coverage/fitness information is initialised before mutation
            # begins. Iteration numbers are negative during this phase.
            self.mlflow_logger.store_time_value(time=str(time.time()), event="Start pre loop")
            iteration_state.initialize_iteration_number(-batched_indexes.shape[0] - 1)
            # Set the first batch
            cur_batch = seedpool.pool[batched_indexes[0]]
            iteration_state.initialize_batch(cur_batch, batched_indexes[0])

            for index_batch_idx in tqdm.tqdm(
                range(len(batched_indexes)),
                "Fuzzing Pre-Initialization: Evaluating Initial Batches",
                colour="yellow",
                leave=False,
            ):
                try:
                    next_index_batch = batched_indexes[index_batch_idx + 1]
                except IndexError:
                    # Only relevant in the last iteration -> then we do not need this as we will mutate
                    # the choosen batch before the main loop
                    next_index_batch = None

                iteration_state.advance_iteration_number()

                # Present to model
                data_input, params = iteration_state.get_batch_as_model_input()
                result = self._model.predict(data_input=data_input, params=params)
                predictions = result["predictions"]
                probabilities = result["probabilities"]
                activations = result["activations"]

                # Compute relevant information
                # update the predictions for the fuzzing seeds
                for seed, pred, prob in zip(cur_batch.flatten(), predictions, probabilities):
                    seed.update_prediction(pred, prob)

                # Now get the relevant coverages
                iteration_state.update_coverage_values(activations=activations, model=self._model)

                # Now initialize the batch_information
                # Update the seedpool
                seedpool.update_batch_from_iteration_state(iteration_state=iteration_state)

                # Now choose the new batch
                if next_index_batch is not None:
                    cur_batch = seedpool.pool[next_index_batch]
                    iteration_state.update_batch(
                        batch=cur_batch, batch_pool_indices=next_index_batch
                    )

            self.logger.info("Pre-Initialization ended")
            self.mlflow_logger.store_time_value(time=str(time.time()), event="End pre loop")

            # ********** MAIN LOOP **********
            self.mlflow_logger.store_time_value(time=str(time.time()), event="Start main loop")

            while not any(tc.check_termination(iteration_state) for tc in termination_criteria):
                # Select and mutate batch for this iteration
                parent_batch, seedpool_cur_batch_indices = (
                    seed_selection_strategy.choose_batches_from_pool(seedpool)
                )
                cur_batch = mutation_strategy.mutate_batch(parent_batch)
                iteration_state.update_batch(
                    batch=cur_batch,
                    batch_pool_indices=seedpool_cur_batch_indices,
                )

                # Update the iteration counter
                iteration_state.advance_iteration_number()
                self.logger.info(f"Starting iteration {iteration_state.current_iteration_number}.")

                # Record which parent seeds were chosen from which slots
                seedpool.log_selection_event(
                    iteration_nr=iteration_state.current_iteration_number,
                    selected_slot_indices=seedpool_cur_batch_indices,
                    parent_batch=parent_batch,
                )

                # pass the batch to the model and get the predictions and activations
                data_input, params = iteration_state.get_batch_as_model_input()
                result = self._model.predict(data_input=data_input, params=params)
                predictions = result["predictions"]
                probabilities = result["probabilities"]
                activations = result["activations"]

                # update the predictions for the fuzzing seeds
                for seed, pred, prob in zip(cur_batch.flatten(), predictions, probabilities):
                    seed.update_prediction(pred, prob)

                # Now get the relevant coverages
                iteration_state.update_coverage_values(activations=activations, model=self._model)

                # Check and update the oracle values
                oracle_scores = oracle.check_oracle(cur_batch)
                iteration_state.update_oracle_scores(oracle_scores)

                # Now all information in the iteration_state object is up to date
                # Update pool
                seedpool.update_batch_from_iteration_state(iteration_state=iteration_state)

                # Store seeds that caused a defect to the defectcorpus and reverse
                # the last mutations such that we do not mutate these seeds further
                fitness_values_to_integrate = np.zeros_like(cur_batch, dtype=float)
                for ind, fuz_seed in np.ndenumerate(cur_batch):
                    if oracle_scores[ind] == 1:
                        defectcorpus.add_defect(
                            seed_to_store=fuz_seed,
                            iteration_nr=iteration_state.current_iteration_number,
                            batch_index=ind[0],
                        )
                        # Replace the defective seed with a fresh backup seed so
                        # we stop mutating the one that already triggered a defect.
                        new_seed, fitness_val = seedpool.get_backup_value()
                        cur_batch[ind] = new_seed
                        fitness_values_to_integrate[ind] = fitness_val

                iteration_state.replace_defected_seeds(
                    new_updated_batch=cur_batch,
                    fitness_values_to_integrate=fitness_values_to_integrate,
                )

                # Add interesting seeds from the current batch to the seedpool
                # (this is what distinguishes fuzzing from Best-of-N, which never
                # writes mutated batches back).
                seedpool.add_to_pool(iteration_state=iteration_state)

            self.mlflow_logger.store_time_value(time=str(time.time()), event="End main loop")
            self.mlflow_logger.log_metric_to_mlflow(
                key="total_nr_of_reversed_mutations",
                value=FuzzingSeed.mutation_of_seeds_reversed,
            )
            self.logger.info("Model Fuzzing Experiment ended")
            run_success = True

        except Exception as e:
            # Log the failure to both the local logger and MLflow, tagging the
            # run with the iteration at which it failed (if available), then
            # re-raise so the caller/CLI sees the failure.
            tb_str = traceback.format_exc()
            self.logger.error("Fuzzing experiment failed", exc_info=True)
            self.mlflow_logger.log_error_to_mlflow(e, tb_str)
            if iteration_state is not None:
                mlflow.set_tag("failed_at_iteration", iteration_state.current_iteration_number)
            self.mlflow_logger.store_time_value(
                time=str(time.time()), event="Run failed - error occurred"
            )
            raise

        finally:
            # Always attempt to persist profiling results, finalize MLflow
            # logging, and close out the run regardless of success/failure.
            if profile is not None:
                try:
                    self.mlflow_logger.store_profiling_results(profile)
                except Exception as e:
                    self.logger.warning(f"Failed to store profiling results: {e}")
            self.mlflow_logger.finalize(success=run_success)
            upload_logs_to_mlflow()
            mlflow.end_run(status="FINISHED" if run_success else "FAILED")
