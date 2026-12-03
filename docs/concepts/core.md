---
icon: material/lightbulb-on-outline
---

# Core Concepts

This page is for readers who have never used **vexeed** before and want to
understand *why* it works the way it does, before diving into configuration
files or architecture diagrams.

If a term here is unfamiliar later on, check the [Glossary](glossary.md) —
every concept introduced on this page has a short entry there too.

!!! tip "Already comfortable with ML testing terminology?"
    You can skip straight to [Get Started](../get-started/index.md) or the
    [Architecture Overview](../architecture/index.md).

## :material-help-circle-outline: Why test a machine-learning model like this?

A machine-learning model is normally evaluated once, on a fixed test set, and
then trusted to behave similarly on new data. In practice, small and
seemingly harmless changes to an input — a typo, a rewritten sentence, a
swapped word — can sometimes flip a model's prediction even though a human
would say the meaning didn't change.

**vexeed** searches for exactly those cases automatically. Instead of relying
only on the fixed test set, it:

1. starts from inputs the model already gets right;
2. creates many small, controlled variations of them ("mutations");
3. asks the model what it thinks of each variation; and
4. flags any variation where the prediction changed unexpectedly.

This idea — generating new test inputs automatically instead of writing them
by hand — is a well-known technique in traditional software testing called
**fuzzing**. vexeed applies the same idea to neural networks.

## :material-dna: Mutating inputs

A **mutation** is a small, automated transformation applied to an input. For
text, this can be as simple as swapping two characters, or as involved as
asking a language model to rewrite one sentence in slang.

The important property a mutation should have is that it is *meaning
preserving*: if the input was "this movie was great" and the true sentiment
is positive, a well-behaved mutation should still describe something
positive. See the [Mutation Catalog](mutation_catalog.md) for every built-in
mutation and an example of what it does to a sentence.

!!! info "Not limited to text"
    The bundled example and every *built-in* mutation happen to target text,
    because that is what the shipped IMDB dataset contains. Nothing in the
    [host/container protocol](../architecture/host_container_communication.md)
    or the seed/resource abstractions is text-specific — the same fuzzing and
    Best-of-N loops work for arbitrary tabular data (numeric features,
    categorical columns, images, or a mix of named columns) as soon as a
    matching mutation exists for that data shape. See
    [Mutation Catalog — Beyond text](mutation_catalog.md#beyond-text-mutations-for-other-modalities)
    and [Write a Custom Strategy](../tutorials/custom_strategy.md) for how to
    add one.

## :material-shield-alert-outline: Metamorphic testing: how do we know something went wrong?

There's no ground truth for "is this mutated sentence still positive?" —
nobody labeled it by hand. vexeed solves this with **metamorphic testing**: a
relationship between an original input and a transformed version of it,
rather than an absolute correct answer.

The rule used by the default oracle is simple:

> If a mutation is assumed to preserve the input's meaning, the model's
> prediction should not change.

If the prediction *does* change after such a mutation, that's a signal worth
investigating — not necessarily a bug, but a **potential defect**: a case
where the model's decision boundary is closer to this input than expected.
Every such case is stored, together with the exact chain of mutations that
produced it, in the **defect corpus**.

!!! info
    A detected defect is a candidate for human review, not an automatic
    verdict. Some mutations can subtly change meaning; the tool preserves
    enough context (original text, mutated text, predictions, mutation
    history) for a person to judge whether it's a genuine issue.

## :material-chart-scatter-plot: Coverage-guided exploration

Randomly mutating inputs forever is wasteful — most random mutations will
look a lot like ones already tried. **Coverage** gives the campaign a way to
measure *how much of the model's internal behaviour* has already been
explored, so it can prioritize inputs that push into new territory.

Concretely, coverage looks at the model's internal activations (the numeric
values inside its hidden layers) and tracks things like: which neurons have
fired above a threshold, or which numeric ranges of activation have been
visited. See [Coverage Metrics Explained](coverage_metrics.md) for the
available metrics and what each one intuitively measures.

## :material-family-tree: The seed pool: an evolving population

Rather than mutating one fixed list of inputs, a full fuzzing campaign
maintains a **seed pool**: a population of inputs that evolves over time,
similar to natural selection.

- Every input in the pool has a **fitness value** describing how "useful" it
  has been (e.g. how much new coverage its descendants produced).
- Each round, batches with higher fitness are more likely to be picked for
  mutation — but weaker batches still get a chance, to keep exploring.
- New mutated batches can replace the weakest existing ones in the pool.

Over many iterations, the population gradually shifts toward the input
lineages that reveal the most interesting model behaviour — while the
[Fitness Functions Explained](fitness_functions.md) page describes exactly
how "usefulness" is computed.

## :material-shield-alert-outline: Two ways to search: fuzzing vs. Best-of-N

vexeed ships two different search strategies, described in detail in
[Campaigns](../campaigns/index.md):

| | Coverage-guided fuzzing | Best-of-N |
|---|---|---|
| Seed pool | Evolves over time; weak batches get replaced | Fixed; nothing is replaced |
| Goal | Explore as much model behaviour as possible | Repeatedly attack a fixed sample of inputs |
| Selection | Probability based on fitness/coverage | Simply "not solved yet" |
| Good for | Long, adaptive search campaigns | Quick, focused attempts against specific inputs |

## :material-docker: Where does the model actually run?

The model runs inside an isolated **Docker container**, completely separate
from the process that manages mutation, coverage, and the seed pool (the
**host**). This means the fuzzing logic doesn't need to know anything about
PyTorch, Transformers, or whatever framework a particular model uses — it
only needs the container to answer two kinds of requests: "predict this" and
"here is training data, prepare yourself."

See [Host and Container Communication](../architecture/host_container_communication.md)
for how these two sides exchange data, and
[Model Integration](../architecture/model_integration.md) for what a model
implementation must provide.

## :material-rocket-launch-outline: The five campaign types

Everything above is put into practice through five kinds of **campaigns**,
each configured in the same YAML file and each producing its own MLflow run:

1. **[Data Parsing](../campaigns/data_parsing.md)** — load a raw dataset file
   into the versioned data store, so later steps can refer to it by name.
2. **[Model Registration](../campaigns/model_registration.md)** — package a
   model implementation, train/evaluate it inside a container, and store the
   result as a versioned artifact.
3. **[Model Prediction](../campaigns/model_prediction.md)** — run a quick,
   one-off sanity check on a registered model.
4. **[Coverage-Guided Fuzzing](../campaigns/model_fuzzing.md)** — the full
   adaptive search described above.
5. **[Best-of-N Testing](../campaigns/best_of_n.md)** — repeated,
   independent mutation attempts against a fixed sample of inputs.

A typical first-time workflow runs them in that order: parse a dataset,
register a model on it, sanity-check it with a prediction, and then run a
fuzzing or Best-of-N campaign. The
[Running Your First Campaign](../get-started/quickstart.md) guide walks
through exactly that with a bundled example.

## :material-map-marker-path: Where to go next

- New to the tool entirely? Continue to [Get Started](../get-started/index.md).
- Want definitions for specific terms? See the [Glossary](glossary.md).
- Curious what a specific mutation, coverage metric, or fitness function
  actually does? See [Mutation Catalog](mutation_catalog.md),
  [Coverage Metrics Explained](coverage_metrics.md), and
  [Fitness Functions Explained](fitness_functions.md).
- Ready for implementation detail? See the
  [Architecture Overview](../architecture/index.md).