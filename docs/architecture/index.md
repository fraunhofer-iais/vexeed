# Architecture Overview

**vexeed** separates campaign orchestration from model execution.

The host process manages testing logic: selecting seeds, applying mutations,
computing coverage, evaluating the oracle, maintaining the seed pool, and
recording experiment results.

Models run in Docker containers. This keeps model-specific dependencies,
tool versions, and hardware requirements isolated from the host process.
A model can therefore use its own Python packages and runtime environment
without changing the environment used by the fuzzing logic.

!!! tip "Looking for a gentler introduction?"
    This page assumes familiarity with the ideas in
    [Core Concepts](../concepts/core.md). If terms like "seed pool",
    "coverage", or "oracle" are new, start there — or look them up
    individually in the [Glossary](../concepts/glossary.md).

## :material-laptop: The host process

The host process is responsible for the lifecycle of every campaign.

It loads and validates the YAML configuration, retrieves registered data and
models, creates the required strategy objects, and starts the model container.
During a testing campaign, it owns all state that changes between iterations.

This includes:

- the seed pool and its fitness values;
- the current mutated batch;
- coverage state;
- oracle results;
- defect-corpus records;
- termination checks; and
- MLflow logging.

The host does not need to know how a model performs inference internally. It
only requires the model to return the outputs requested by the tool.

## :material-docker: The model container

The Docker container is responsible for loading and executing one model.

During registration, the container initializes the user model, optionally
trains it, and serializes the prepared model artifact. During prediction and
testing, the container loads that prepared model once and serves inference
requests.

The container provides a small Flask service with endpoints for prediction,
registration, and, when supported by the model, tokenization.

!!! info
    Starting a new model container replaces the existing one, so only one
    model container can run at a time.

## :material-connection: Shared infrastructure

Several tool components are used by more than one campaign.

The data store manages versioned tabular datasets. The image store retains
Docker images so unchanged model environments can be reused. The model store
keeps registered model archives and their version lineage. See
[Storage Architecture](storage.md) for how these stores are implemented.

MLflow records campaign configuration, metrics, artifacts, errors, coverage
values, and test-corpus results. The
[result viewer](../get-started/view_the_results.md) can later retrieve these
artifacts to inspect a run.

## :material-puzzle-outline: Campaign orchestration

All campaign types derive from a common experiment base.

The shared base initializes logging, the data store, MLflow connectivity, and
the campaign-specific MLflow logger. Concrete campaigns then implement their
own execution logic.

[Data parsing](../campaigns/data_parsing.md) creates data artifacts.
[Model registration](../campaigns/model_registration.md) creates model
artifacts. [Prediction](../campaigns/model_prediction.md) runs a single
inference pass. [Fuzzing](../campaigns/model_fuzzing.md) and
[Best-of-N](../campaigns/best_of_n.md) campaigns run iterative mutation-based
testing loops.

!!! tip
    The same registered model can be used by prediction, fuzzing, and Best-of-N
    campaigns. Registration is therefore normally performed before testing
    campaigns begin.

## :material-shield-check-outline: Failure handling

Campaign execution is wrapped so that failures are recorded before the error is
returned to the caller.

When an unhandled exception occurs, the tool stores the traceback in
MLflow, marks the run as failed, and records the current fuzzing iteration when
one is available. Finalization still attempts to upload accumulated logs and
artifacts.

This makes interrupted or failed experiments visible in MLflow rather than
leaving incomplete local output without context. See
[Troubleshooting & FAQ](../reference/troubleshooting.md) if a campaign fails
and you're not sure why.

## :material-book-open-page-variant-outline: Architecture pages

The architecture documentation explains how the tool is structured and how
its main components work together.

- :material-connection: [Host and Container Communication](host_container_communication.md)  
  Explains how the host process exchanges prediction inputs, registration data,
  activations, and model artifacts with Docker containers.

- :material-database-outline: [Storage Architecture](storage.md)  
  Describes versioned data artifacts, Docker-image reuse, registered model
  archives, SQL metadata, and local or S3-compatible storage backends.

- :material-bug-outline: [The Fuzzing Loop](fuzzing_loop.md)  
  Describes pre-loop initialization, seed selection, mutation, model
  evaluation, coverage updates, oracle checks, defect storage, and pool
  replenishment.

- :material-state-machine: [Iteration State](iteration_state.md)  
  Explains how iteration-scoped data is tracked and why the tool enforces
  a strict order for prediction, coverage, oracle evaluation, defect
  replacement, and pool writeback.

- :material-puzzle-outline: [Strategy System and Extensions](strategy_system.md)  
  Introduces the registry-based strategy design, configuration discriminators,
  built-in extension points, and project-specific strategies in the
  `custom_strategies` folder.

- :material-brain: [Model Integration](model_integration.md)  
  Documents the model contract, registration lifecycle, prediction result
  requirements, activation handling, transport-safe resources, and local model
  dependencies.

!!! tip "Extending or maintaining the tool itself"
    See [Contributing](../contributing.md) for a map of the source tree and
    the invariants that must be preserved when modifying core campaign logic.