---
icon: material/target
---

# Model Prediction

The prediction campaign runs a [registered model](model_registration.md) on a
supplied list of inputs.

It does not create mutations, maintain a seed pool, compute coverage, or apply
an oracle. Its purpose is to inspect ordinary model output.

## :material-brain: Loading a registered model

The configured model name identifies the model artifact to load.

```yaml
prediction:

  - model:

      name: IMDB/Distilbert
      prediction_parameters:
        batch_size: 64
    logging:
      console_level: INFO
    input:

      - This movie was enjoyable and well acted.
      - The plot was confusing and the ending was disappointing.

```

The tool loads the model artifact, starts the
[model container](../architecture/host_container_communication.md), sends the
inputs for inference, and records the returned predictions.

## :material-tune: Prediction parameters

The `prediction_parameters` block is passed to the model's `predict()` method.

Parameters are model-specific, but batch size is commonly used:

```yaml
prediction_parameters:
  batch_size: 64
```

The prediction campaign disables activation and logit collection by default.
Those outputs are normally needed only by coverage-guided testing campaigns.

## :material-information-outline: When to use prediction

Use a prediction campaign when you want to:

- verify that a model was registered successfully;
- inspect classifications for a small set of inputs;
- compare the behaviour of registered model versions; or
- check model output before beginning a [fuzzing campaign](model_fuzzing.md).

!!! note
    Prediction uses the same containerized serving mechanism as fuzzing, but it
    performs a single inference pass instead of an iterative testing process.