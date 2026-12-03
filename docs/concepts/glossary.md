---
icon: material/book-alphabet
---

# Glossary

Short definitions for terms used throughout the documentation. If you are
completely new to the tool, read [Core Concepts](core.md) first — this page
is meant for looking up a specific term, not for learning the ideas in order.

## A

**Artifact**
: Any versioned object managed by the tool's [stores](../architecture/storage.md):
  a parsed dataset (data artifact), a Docker image (container image
  artifact), or a registered model (model artifact). Identified by a
  `domain`, `name`, and content `hash`.

## B

**Backup seed**
: A fresh, lightly-used seed drawn from the pool's original resources and
  used to replace a seed that just triggered the oracle, so the exact defect
  isn't mutated again. See [Defect storage](../architecture/fuzzing_loop.md#defect-storage).

**Batch**
: A group of seeds that are selected, mutated, evaluated, and scored together
  in one step. The seed pool is organized as rows ("slots"), each holding one
  batch. See `pool_batch_size` in [Model Fuzzing](../campaigns/model_fuzzing.md).

**Best-of-N**
: A campaign type that makes `k` independent mutation attempts against each
  of `n` fixed original seeds, for a fixed number of rounds, without ever
  changing the pool's composition. See [Best-of-N Testing](../campaigns/best_of_n.md)
  and the related [Best-of-N Jailbreaking paper](https://arxiv.org/abs/2412.03556).

## C

**Campaign**
: One configuration-driven run of the tool: parsing, registration,
  prediction, fuzzing, or Best-of-N. Every campaign type produces its own
  MLflow experiment. See [Campaigns](../campaigns/index.md).

**Coverage**
: A measurement of how much of a model's internal activation behaviour has
  been explored so far. Comes in several flavours (`total`, `new`, `batch`)
  and several metric styles (`neuron_activation`, `k_multisection`,
  `jensen_shannon`). See [Coverage Metrics Explained](coverage_metrics.md).

## D

**Data artifact**
: A versioned, parsed dataset stored by the [data store](../architecture/storage.md),
  made up of one or more Parquet tables ("atoms"). Referenced later through
  SQL, e.g. `SELECT review FROM "IMDB"."development_set"`.

**Defect / Defect corpus**
: A **defect** is a mutated seed whose prediction no longer matches its
  expected label, as flagged by the oracle. Every defect is appended to the
  **defect corpus**, a CSV file with the original input, mutated input,
  predictions, and mutation history, viewable in the
  [Seed Visualizer](../streamlit-and-visualizations/seed_visualizer.md).

**Discriminator**
: The config field (usually `style` or `type`) that tells the
  [strategy registry](../architecture/strategy_system.md) which concrete
  implementation to build, e.g. `oracle.style: metamorphic`.

**Domain**
: A logical namespace grouping related artifacts (datasets, images, models),
  configured via the `DOMAIN` environment variable or a `domain` field.

## F

**Fitness function**
: The logic that assigns a numeric "usefulness" score to each batch in the
  seed pool, used to bias selection toward more productive lineages. See
  [Fitness Functions Explained](fitness_functions.md).

**Fuzzing loop**
: The repeating cycle of select → mutate → predict → measure coverage →
  check oracle → update pool that drives a coverage-guided fuzzing campaign.
  See [The Fuzzing Loop](../architecture/fuzzing_loop.md).

## G

**GenAI client**
: The tool's wrapper around an OpenAI-compatible chat-completions API, used
  by `type: LLM` mutations to request sentence rewrites from a language
  model. Configured under `mutation_strategy.genai_client`.

## I

**Identity backup mutation**
: A no-op mutation automatically substituted whenever a real mutation fails
  (e.g. an LLM timeout, or a rule-based augmenter raising an error), so the
  campaign can continue instead of crashing.

**Iteration**
: One cycle of the main fuzzing/Best-of-N loop, numbered starting at `0`.
  Negative iteration numbers are used internally during the pre-loop. See
  [Iteration State](../architecture/iteration_state.md).

## J

**Jensen-Shannon divergence**
: A symmetric, bounded measure of the difference between two probability
  distributions. Vexeed applies it to activation-bucket distributions as a
  coverage signal. For the original formulation, see [Divergence Measures
  Based on the Shannon Entropy](https://doi.org/10.1109/18.61115); for vexeed's
  adaptation, see [Coverage Metrics Explained](coverage_metrics.md).

## K

**k-multisection coverage**
: A coverage metric that divides each neuron's activation range into `k`
  equal sections (plus two boundary sections) and tracks which sections have
  been visited. This is adapted from the k-multisection criterion described in
  [DeepGauge](https://arxiv.org/abs/1803.07519). See [Coverage Metrics Explained](coverage_metrics.md)
  for vexeed's implementation details.

## M

**Metamorphic oracle**
: The default, built-in [oracle](#o) that flags a seed as a defect whenever
  its current prediction differs from its original expected label.

**Model container**
: The Docker container that loads one registered model and serves
  prediction/registration/tokenization requests over a small Flask API. See
  [Host and Container Communication](../architecture/host_container_communication.md).

**Model registration**
: The campaign that trains/evaluates a model inside a container and stores
  the result as a versioned model artifact. See
  [Model Registration](../campaigns/model_registration.md).

**Mutation**
: A single, automated transformation applied to one input. The built-in
  catalog covers text — **rule-based** (deterministic edits like character
  swaps) and **LLM-based** (a language model rewrites a sentence according to
  a prompt) — but the abstraction itself is data-type agnostic: a custom
  mutation can target tabular, numeric, or image data in exactly the same
  way. See the [Mutation Catalog](mutation_catalog.md).

## N

**Neuron activation coverage**
: A coverage metric that considers a neuron "covered" once its activation
  value crosses a configured threshold. See
  [Coverage Metrics Explained](coverage_metrics.md) and the original
  [DeepXplore paper](https://arxiv.org/abs/1705.06640).

## O

**Oracle**
: The component that decides whether a seed's current behaviour is
  "interesting" or a potential defect — normally by comparing the current
  prediction to the seed's original label (see **Metamorphic oracle**).

**Original resource / origin resource**
: The unmodified input a seed's entire mutation lineage descends from. Every
  mutated child seed still keeps a reference back to its origin resource,
  used for diversity tracking and backup-seed selection.

## P

**Pool / seed pool**
: The 2D grid of seed batches that a fuzzing or Best-of-N campaign
  maintains, along with each slot's fitness value. See
  [Seed Pool Analysis](../streamlit-and-visualizations/seed_pool_analysis.md)
  for how to inspect its evolution.

**Pool batch size**
: The number of seeds stored together in one pool slot (`seed_pool.pool_batch_size`).

**Prediction**
: The campaign that runs a registered model on a fixed list of inputs, with
  no mutation or coverage involved — used for sanity checks. See
  [Model Prediction](../campaigns/model_prediction.md).

## R

**Registry**
: The internal lookup table that maps a discriminator value (e.g.
  `style: neuron_activation`) to the Python class that implements it. See
  [Strategy System and Extensions](../architecture/strategy_system.md).

**Resource**
: An immutable wrapper around one seed's input value — text, image bytes, a
  numeric/tabular value, or a dict of named fields (e.g. several table
  columns) — responsible for converting itself into a transport-safe row for
  the model container.

## S

**Seed**
: One tracked input, wrapping a resource together with its expected label,
  prediction history, and mutation history. The basic unit the fuzzing loop
  operates on.

**Seed selection strategy**
: The logic that picks which batches from the pool get mutated in a given
  iteration, e.g. `fitness_based` (probability proportional to fitness) or
  `best_of_n` (all unsolved batches).

**Strategy**
: Any pluggable, registry-resolved behaviour: a mutation, oracle, coverage
  metric, fitness function, termination criterion, or seed-selection method.
  See [Strategy System and Extensions](../architecture/strategy_system.md).

## T

**Termination criterion**
: A configured condition that stops a fuzzing campaign, e.g. a maximum
  iteration count, a runtime limit, insufficient pool diversity, or every
  seed being over-mutated. Multiple criteria are combined with OR logic.

**Tracking URI (MLflow)**
: The address of the MLflow server that a campaign logs its configuration,
  metrics, and artifacts to. Resolved from `--mlflow-uri`,
  `MLFLOW_TRACKING_URI`, or `MLFLOW_HOST`/`MLFLOW_PORT`. See
  [Configuration](../get-started/configuration.md).
