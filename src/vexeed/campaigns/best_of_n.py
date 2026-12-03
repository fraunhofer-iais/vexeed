"""Best-of-N jailbreaking campaign.

Runs a Best-of-N attack loop: in each iteration the value-based selection
strategy picks the most promising seed batch, mutates it, queries the model,
checks the oracle for defects, and stores any jailbreaks in the test corpus.

Unlike fuzzing, Best-of-N:
- Uses a fixed value-based seed selection (not fitness-based).
- Uses a Best-of-N fitness function (not coverage-driven).
- Derives its termination from the ``n`` parameter (iteration count = n).
- Never writes mutated batches back into the seed pool.
- Uses MetamorphicOracle (algorithm-fixed).
- Uses BestOfN seed initialization (algorithm-fixed).
"""

from __future__ import annotations

import time
import traceback
from cProfile import Profile
from tempfile import TemporaryDirectory
from typing import Annotated

import mlflow
import numpy as np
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
from vexeed.store.base import DataSpec, ModelStore, OCIStore
from vexeed.strategies.fitness.best_of_n import FitnessFunctionBestOfN
from vexeed.strategies.oracle.metamorphic import MetamorphicOracle
from vexeed.strategies.seed_initializer.columnar import BestOfNSeedSelection, SeedPopulationBuilder
from vexeed.strategies.seed_selection.best_of_n import BestOfNSeedSelectionStrategy
from vexeed.strategies.termination.iteration_count import IterationCountTermination
from vexeed.utils.custom_exceptions import ConfigurationError
from vexeed.utils.helper import get_seed_from_time
from vexeed.utils.logger import upload_logs_to_mlflow
from vexeed.utils.strict_model import StrictSpec


class ModelBestOfNJailbreaking(Experiment):
    """Runs a Best-of-N jailbreaking attack against a generative model.

    Algorithm-fixed components (hardcoded, not configurable):
    - ValueBasedSeedSelectionStrategy
    - FitnessFunctionBestOfN
    - IterationCountTermination (derived from ``n``)
    - MetamorphicOracle
    - BestOfNSeedSelection (initial seed initialization)

    Config-driven components (user-selectable via registry):
    - Mutation strategy
    - Coverage model(s)
    """

    experiment_name = "BestOfNJailbreaking"

    class Spec(StrictSpec):
        """Top-level specification for a Best-of-N jailbreaking campaign."""

        model: Model.Spec
        logging: Experiment.LoggingSpec

        run_name: str | None = None
        analytics: bool = False
        track_mlflow_system_metrics: bool = False

        n: int = Field(gt=0, description="Number of rounds / main-loop iterations.")
        k: int = Field(gt=0, description="Number of candidates per batch.")

        mutation_strategy: ProbBasedMutationEngine.Spec

        coverage_model: list[Annotated[BaseCoverageSpec, registry.coverage.union]] = Field(
            default_factory=list, description="Optional coverage metrics to compute."
        )

        data_spec: DataSpec = Field(description="Data specification for the initial seeds.")

        random_seed: int = Field(default_factory=get_seed_from_time)
        profile_code: bool = False

        @model_validator(mode="after")
        def validate_dimensions(self):
            """Ensures both ``n`` and ``k`` are strictly positive.

            (Redundant with the ``gt=0`` field constraints, kept as an explicit
            safety net / clearer error message.)
            """
            if self.n <= 0 or self.k <= 0:
                raise ValueError("Both 'n' and 'k' must be positive integers.")
            return self

    def __init__(self, spec: ModelBestOfNJailbreaking.Spec) -> None:
        """Initialises stores/model handles and logs the campaign configuration.

        Args:
            spec (ModelBestOfNJailbreaking.Spec): Validated campaign specification.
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
        """Runs the Best-of-N jailbreaking loop.

        Args:
            debug: Flag to enable debug mode.
            profile: Optional cProfile.Profile object for performance profiling.
        """
        spec = self._spec
        self.mlflow_logger.log_spec(spec)

        run_success = False
        iteration_state = None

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

                # ---------- ALGORITHM-FIXED COMPONENTS ----------
                # These are intentionally not configurable: Best-of-N always
                # uses value-based seed selection, its own fitness function,
                # and the metamorphic oracle.
                seed_selection_strategy = BestOfNSeedSelectionStrategy()
                fitness_function = FitnessFunctionBestOfN()
                oracle = MetamorphicOracle()

                # ---------- COVERAGE MODEL ----------
                # Build (or reuse, via registry caching) each configured coverage
                # instance and group coverage_type aliases per instance.
                coverage_model = {}
                for cov_spec in spec.coverage_model:
                    cov_inst = registry.coverage.create(
                        cov_spec,
                        model=self._model,
                        data_store=self._data_store,
                        pool_batch_size=spec.k,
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

                # ---------- MUTATION STRATEGY (config-driven) ----------
                mutation_strategy = ProbBasedMutationEngine(
                    spec.mutation_strategy,
                    mlflow_logger=self.mlflow_logger,
                    random_seed=spec.random_seed,
                    genai_client=genai_client,
                )
                self.mlflow_logger.mutation_list = mutation_strategy.mutations

                # ---------- SEED POOL (algorithm-fixed initialization) ----------
                # Pool size is fixed to n * k: exactly one batch of k candidates
                # per iteration, for n iterations, with no growth beyond that.
                seedpool = SeedPool(
                    spec=SeedPool.Spec(
                        data_spec=spec.data_spec,
                        initial_pool_size=spec.n * spec.k,
                        pool_batch_size=spec.k,
                        max_pool_size=spec.n * spec.k,
                        history_depth=1,
                        nr_considered_for_removal=1,
                        seed_initialization=SeedPopulationBuilder.Spec(
                            modality="columnar",
                            method=BestOfNSeedSelection.Spec(type="best_of_n"),
                        ),
                    ),
                    fitness_function=fitness_function,
                    model=self._model,
                    data_store=self._data_store,
                    random_seed=spec.random_seed,
                    mlflow_logger=self.mlflow_logger,
                    model_prediction_parameters=spec.model.prediction_parameters,
                )

                # ---------- TERMINATION (algorithm-fixed, derived from n) ----------
                termination_criterion = IterationCountTermination(
                    spec=IterationCountTermination.Spec(
                        style="iteration_count_termination",
                        max_iterations=spec.n,
                    ),
                    seedpool=seedpool,
                )

            # ---------- DEFECTCORPUS ----------
            # Stores any seed that triggers the oracle (i.e. a successful jailbreak).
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

            # Before starting the main loop -> Make sure each unmutated seed in the pool is presented
            # once to the model -> also use this to initialize values
            # Choose the seeds to present <- make sure to choose same batchsize etc
            batched_indexes = np.arange(spec.n).reshape(1, spec.n)

            # ********** PRE-LOOP **********
            # In case of BestOfN the pre loop is simpler than in the fuzzing experiment
            # Cycle through the batches and present to model
            # nr_iter is negative for these pre steps before the main loop
            self.mlflow_logger.store_time_value(time=str(time.time()), event="Start pre loop")
            iteration_state.initialize_iteration_number(-2)
            # Set the batch

            cur_batch = seedpool.pool[batched_indexes[0]]
            iteration_state.initialize_batch(cur_batch, batched_indexes[0])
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

            self.logger.info("Pre-Initialization ended")
            self.mlflow_logger.store_time_value(time=str(time.time()), event="End pre loop")

            # ********** MAIN LOOP **********
            # Start the main fuzzing loop
            # Set the initial batch
            self.mlflow_logger.store_time_value(time=str(time.time()), event="Start main loop")

            while not termination_criterion.check_termination(iteration_state):
                # Select parent batch via value-based strategy
                parent_batch, seedpool_cur_batch_indices = (
                    seed_selection_strategy.choose_batches_from_pool(seedpool)
                )

                # Mutate parent batch BEFORE update_cur_batch (matches fuzzing pattern)
                cur_batch = mutation_strategy.mutate_batch(parent_batch)

                # Update current batch ONCE per iteration (logs previous iteration + resets flags)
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

                # ---------- PREDICT ----------
                data_input, params = iteration_state.get_batch_as_model_input()
                result = self._model.predict(data_input=data_input, params=params)
                predictions = result["predictions"]
                probabilities = result["probabilities"]
                activations = result["activations"]

                for seed, pred, prob in zip(cur_batch.flatten(), predictions, probabilities):
                    seed.update_prediction(pred, prob)

                # ---------- COVERAGE ----------
                iteration_state.update_coverage_values(activations=activations, model=self._model)

                # ---------- ORACLE ----------
                oracle_scores = oracle.check_oracle(cur_batch)
                iteration_state.update_oracle_scores(oracle_scores)

                # ---------- UPDATE POOL ----------
                seedpool.update_batch_from_iteration_state(iteration_state=iteration_state)

                # ---------- HANDLE DEFECTIVE SEEDS ----------

                # Store seeds that caused a defect to the defect corpus and reverse the last muatations
                # such that we do not mutate these seeds further
                fitness_values_to_integrate = np.zeros_like(cur_batch, dtype=float)
                for ind, fuz_seed in np.ndenumerate(cur_batch):
                    if oracle_scores[ind] == 1:
                        defectcorpus.add_defect(
                            seed_to_store=fuz_seed,
                            iteration_nr=iteration_state.current_iteration_number,
                            batch_index=ind[0],
                        )
                        # Replace the defective seed with a fresh backup seed so
                        # we stop mutating the one that already jailbroke the model.
                        new_seed, fitness_val = seedpool.get_backup_value()
                        cur_batch[ind] = new_seed
                        fitness_values_to_integrate[ind] = fitness_val

                iteration_state.replace_defected_seeds(
                    new_updated_batch=cur_batch,
                    fitness_values_to_integrate=fitness_values_to_integrate,
                )

                # BestOfN does not write batches back to pool; keep the state machine satisfied
                iteration_state.update_batch_pool_writeback_indices(None)

            self.mlflow_logger.store_time_value(time=str(time.time()), event="End main loop")

            self.mlflow_logger.log_metric_to_mlflow(
                key="total_nr_of_reversed_mutations",
                value=FuzzingSeed.mutation_of_seeds_reversed,
            )
            self.logger.info("Model BestOfNJailbreaking Experiment ended")
            run_success = True

        except Exception as e:
            # Log the failure to both the local logger and MLflow, tagging the
            # run with the iteration at which it failed (if available), then
            # re-raise so the caller/CLI sees the failure.
            tb_str = traceback.format_exc()
            self.logger.error("BestOfN experiment failed", exc_info=True)
            self.mlflow_logger.log_error_to_mlflow(e, tb_str)
            if iteration_state is not None:
                mlflow.set_tag(
                    "failed_at_iteration",
                    iteration_state.current_iteration_number,
                )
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
