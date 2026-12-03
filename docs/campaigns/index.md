# Campaigns

A campaign is a configuration-driven execution of one part of the tool's
testing workflow. Campaigns use the same [storage](../architecture/storage.md),
[container](../architecture/host_container_communication.md), and MLflow
infrastructure, but each one has a different responsibility.

A typical workflow starts by parsing a dataset, then registering a model, and
finally running predictions or testing campaigns against that registered model.

!!! tip
    New to these ideas? [Core Concepts](../concepts/core.md) explains why
    each campaign type exists before diving into configuration details below.

## :material-scale-balance: Choosing a campaign at a glance

| Campaign | Purpose | Needs a registered model? | Produces |
|---|---|---|---|
| [Data Parsing](data_parsing.md) | Load a dataset into the versioned data store. | No | A data artifact, queryable via SQL. |
| [Model Registration](model_registration.md) | Train/evaluate a model and store it as a versioned artifact. | No (creates one) | A model artifact + Docker image. |
| [Model Prediction](model_prediction.md) | One-off inference on a small list of inputs. | Yes | Console/MLflow-logged predictions. |
| [Coverage-Guided Fuzzing](model_fuzzing.md) | Adaptive, coverage-driven search for defects over many iterations. | Yes | An evolving seed pool, coverage history, and a defect corpus. |
| [Best-of-N Testing](best_of_n.md) | Repeated, independent mutation attempts against a fixed sample of inputs. | Yes | A defect corpus (no evolving pool). |

## Available campaigns

### :material-table-arrow-right: Data parsing

Data parsing loads a source dataset and stores it as a versioned data artifact.
Later campaigns refer to its tables through SQL queries instead of relying on
the original file path.

[Read about data parsing](data_parsing.md)

### :material-package-variant-closed: Model registration

Model registration packages a model implementation and its dependencies,
creates or reuses a Docker image, prepares the model inside the container, and
stores the resulting model artifact.

[Read about model registration](model_registration.md)

### :material-target: Model prediction

Prediction loads a registered model and evaluates explicitly supplied inputs.
It is useful for checking that a model was registered successfully or for
manually inspecting its output.

[Read about model prediction](model_prediction.md)

### :material-bug-outline: Coverage-guided fuzzing

Fuzzing maintains an evolving seed pool. It repeatedly mutates selected seeds,
measures coverage, detects prediction changes, and feeds useful descendants
back into the pool.

[Read about model fuzzing](model_fuzzing.md)

### :material-shield-alert-outline: Best-of-N testing

Best-of-N tests a fixed set of original seeds with repeated mutation attempts.
A seed is considered successful when at least one candidate triggers the
metamorphic oracle.

[Read about Best-of-N testing](best_of_n.md)

!!! tip "One configuration file, multiple runs"
    Every top-level campaign key contains a list. Multiple entries under the
    same key are executed sequentially and create separate MLflow runs.