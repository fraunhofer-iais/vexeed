---
title: About
---
<div align="center">
<img src="assets/logo.png" width="300">
</div>
**vexeed** is a tool for systematically testing machine-learning models
with mutated inputs.

Rather than relying only on fixed test datasets, it starts with valid examples,
creates controlled variations of them, and observes whether the model still
behaves as expected. The goal is to uncover inputs that expose weaknesses in a
model's robustness, consistency, or decision boundaries.

The tool is designed around text-classification models, while its internal
resource and transport abstractions also support more general inputs.

At its core, vexeed uses a genetic algorithm to guide the search for
interesting test cases. It maintains a population of seed inputs, mutates
them to produce new candidates, evaluates their fitness using coverage and
other campaign signals, and carries the most useful candidates forward into
later iterations. In this way, the campaign evolves test inputs instead of
relying on unguided random generation.

!!! abstract "In short"
    The tool selects seed inputs, mutates them, runs the model in an
    isolated container, measures internal coverage, and stores suspicious
    prediction changes as test cases for inspection.

!!! tip "New here?"
    This page gives a narrative overview and assumes some familiarity with
    ML-testing terminology. For a slower, definition-first introduction,
    start with [Core Concepts](concepts/core.md) or look up any unfamiliar
    term in the [Glossary](concepts/glossary.md).

## :material-flask-outline: What happens during a test campaign

![Campaigns Flowchart](assets/flowchart-dark.png)

A campaign begins with a set of seed inputs from a versioned dataset. Before
mutation starts, the tool evaluates these original inputs to establish a
baseline: their predictions, confidence values, and—when required—the model
activations used for coverage measurement.

During the campaign, the tool repeatedly selects seed batches and creates
new child inputs through mutation. The mutated inputs are sent to the model,
which returns predictions and optional internal activations. The host process
uses this information to decide which inputs are worth exploring further.

When a mutation changes a prediction that should remain stable, the resulting
input is recorded as a potential defect. The stored result includes the
original input, mutated input, prediction metadata, and mutation history.

## :material-dna: Mutating real inputs

Mutations are intended to produce variations that remain close to the meaning
of the original input.

For text models, the tool provides lightweight rule-based transformations,
such as character swaps, spelling mistakes, word deletion, and word swaps. It
can also use an OpenAI-compatible language-model endpoint for sentence-level
rewrites, including paraphrases or custom prompt-based transformations. See
the [Mutation Catalog](concepts/mutation_catalog.md) for a full list with
before/after examples.

Mutation failures do not stop a campaign. If a mutation cannot produce a valid
result, the tool records an identity backup mutation and continues with an
unchanged child input. This keeps the testing loop resilient while preserving a
trace of what happened.

## :material-chart-scatter-plot: Coverage-guided exploration

A campaign does more than generate random variations. It can use model
activations as a signal for deciding where to explore next.

The tool includes neuron-activation coverage, k-multisection coverage,
and Jensen-Shannon-based coverage. These metrics describe different aspects of
how the model's internal activation space has been exercised. See
[Coverage Metrics Explained](concepts/coverage_metrics.md) for what each one
intuitively measures.

Coverage can be used by a fitness function to prioritize seed batches that
produce useful or previously unseen behaviour. This makes the fuzzing process
an adaptive search: inputs that lead to interesting model activity are more
likely to influence future iterations. See
[Fitness Functions Explained](concepts/fitness_functions.md) for the
available strategies.

!!! note "Coverage is optional for Best-of-N"
    Best-of-N campaigns can collect coverage information, but their selection
    logic is based on whether mutation attempts successfully trigger the
    configured oracle rather than on coverage fitness.

## :material-seed-outline: Evolving seed populations

Standard fuzzing campaigns maintain a seed pool: a population of input batches
that evolves over time.

Each seed retains its lineage, including its original resource, expected label,
prediction state, mutation count, and a bounded mutation history. The pool
assigns a fitness value to each batch and uses it to guide later selection.

Newly generated batches can replace weaker entries in the pool. This allows the
campaign to move away from unproductive inputs and concentrate effort on
lineages that produce useful coverage or interesting behaviour.

The tool also tracks seed diversity and mutation depth. Campaigns may stop
when the pool becomes too homogeneous or when all remaining seeds have already
been mutated beyond a configured limit.

## :material-shield-alert-outline: Metamorphic defect detection

The default oracle follows a metamorphic-testing approach.

A seed begins with an expected label. If a configured mutation is assumed to
preserve the relevant meaning of the input, the model should normally retain
the same label. A changed prediction is therefore treated as a potential
robustness defect.

This is deliberately a practical signal rather than a final verdict. Some
mutations may alter meaning in subtle ways, and model behaviour must always be
reviewed in the context of the intended application. The tool preserves
enough context to support that review instead of treating every detected label
change as a confirmed failure.

## :material-docker: Isolated model execution

Models are executed inside Docker containers so that their dependencies,
runtime environment, and hardware requirements remain separate from the
fuzzing host process.

The host is responsible for campaign orchestration: it manages seed selection,
mutation, coverage, fitness, defect storage, and experiment logging. The model
container is responsible for loading the registered model and serving
prediction requests.

This separation allows models with different dependency stacks to be tested
through the same tool interface.

A model implementation supplies three core operations:

- `setup()` prepares the model, optionally training or evaluating it;
- `predict()` returns predictions, probabilities, and optional activations; and
- `get_signature()` describes the model interface for MLflow.

See [Bring Your Own Model](tutorials/bring_your_own_model.md) for a
step-by-step tutorial implementing this interface from scratch.

## :material-database-outline: Reproducible experiments

The tool treats data, container images, and trained models as versioned
artifacts.

Parsed datasets are stored as versioned tabular artifacts. Registered models
are archived with their metadata and container-image association. Container
images can be reused when the generated build environment has not changed.

This enables campaigns to refer to datasets and models by logical identifiers
instead of depending directly on local source paths. The resulting lineage
helps make experiments reproducible and easier to compare.

## :material-chart-timeline-variant: Results and investigation

Campaign state and results are recorded in MLflow throughout execution. This
includes configuration, metrics, coverage values, seed-pool activity, mutation
events, profiling output, and failure information.

Potential defects are written to a dedicated defect corpus. Each record keeps
the texts involved in the mutation, prediction information, mutation counts,
and available history snapshots. These records can be inspected in MLflow or
through the Streamlit-based result viewer.
