---
icon: material/robot-outline
---

# Tutorial: Bring Your Own Model

This tutorial builds the **smallest possible model** that satisfies the
tool's [model contract](../architecture/model_integration.md), registers it,
and runs a prediction against it. Unlike the bundled DistilBERT/LSTM
examples, this model uses no machine-learning library at all — the goal is
to make the required interface completely concrete before you plug in a real
model.

!!! info "Before you start"
    Complete [Installation](../get-started/installation.md) and
    [Configuration](../get-started/configuration.md) first, and have a
    parsed dataset available (see
    [Bring Your Own Dataset](bring_your_own_dataset.md), or reuse the
    bundled IMDB example).

## :material-format-list-checks: The contract, in one paragraph

A model is one Python class with exactly three methods: `setup()` (called
once, during registration, to load/train/evaluate), `predict()` (called
every time the tool needs a prediction, and must optionally return
activations for coverage), and `get_signature()` (returns an MLflow
signature describing the model's parameters). Everything else — mutation,
coverage, the seed pool — is handled entirely by the host and never needs to
know these internals.

## :material-numeric-1-circle-outline: Write the model class

Create `models/text/keyword_model.py`:

```python
"""
A minimal, dependency-free sentiment model used to demonstrate the model
contract. Classifies text as 'positive' if it contains more positive
keywords than negative ones, and 'negative' otherwise.
"""

import sys
from typing import Any

from mlflow.models.signature import ModelSignature
from mlflow.types.schema import ColSpec, ParamSchema, ParamSpec, Schema

sys.path.append("..")
from base_model import BaseModel

POSITIVE_WORDS = {"great", "good", "excellent", "amazing", "wonderful", "love"}
NEGATIVE_WORDS = {"bad", "terrible", "awful", "boring", "hate", "worst"}


class KeywordSentimentModel(BaseModel):
    """Toy sentiment model based on keyword counting."""

    def setup(self, datasets=None, params=None):
        # No weights to load and nothing to train: this model is stateless.
        # A model trained from scratch would use `datasets["train_data"]`
        # here instead, and could optionally evaluate on `datasets["test_data"]`
        # and return a metrics dict.
        return None

    def predict(self, input_data, params):
        if isinstance(input_data, str):
            input_data = [input_data]

        predictions = []
        probabilities = []
        for text in input_data:
            words = text.lower().split()
            pos = sum(w in POSITIVE_WORDS for w in words)
            neg = sum(w in NEGATIVE_WORDS for w in words)
            total = max(pos + neg, 1)

            if pos >= neg:
                predictions.append("positive")
                probabilities.append(0.5 + 0.5 * (pos / total))
            else:
                predictions.append("negative")
                probabilities.append(0.5 + 0.5 * (neg / total))

        return {
            "predictions": predictions,
            "probabilities": probabilities,
            "logits": None,
            # This model has no internal layers, so it cannot support
            # activation-based coverage. Fuzzing campaigns using this model
            # would need to skip coverage_model, or use a real model instead.
            "activations": None,
        }

    def get_signature(self) -> ModelSignature:
        return ModelSignature(
            inputs=Schema([ColSpec("string", "value")]),
            outputs=Schema(
                [
                    ColSpec("string", "predictions"),
                    ColSpec("double", "probabilities"),
                ]
            ),
            params=ParamSchema(
                [
                    ParamSpec("return_activations", "boolean", default=False),
                    ParamSpec("return_logits", "boolean", default=False),
                    ParamSpec("batch_size", "long", default=64),
                ]
            ),
        )
```

!!! warning
    The main model file must define **exactly one class**. If you need
    helper classes, put them in a separate file and declare it under
    `dependencies.local` (see [Local dependencies](../architecture/model_integration.md#local-dependencies)).

## :material-numeric-2-circle-outline: Register it in a campaign config

```yaml
registration:

  - logging:

      console_level: "INFO"
    model:
      name: "IMDB/KeywordModel"
      module: "models/text/keyword_model.py"
      dependencies:
        external: []
        local:

          - "models/text/base_model.py"

    base_image: "python@sha256:551c9529e77896518ac5693d7e98ee5e12051d625de450ac2a68da1eae15ec87"
    additional_parameters:
      evaluate: True
      batch_size: 64
    test_data:
      input_data:
        type: "sql"
        value: |
          SELECT review FROM "IMDB"."development_set" WHERE set = 'test'
      label_data:
        type: "sql"
        value: |
          SELECT sentiment FROM "IMDB"."development_set" WHERE set = 'test'


prediction:

  - model:

      name: "IMDB/KeywordModel"
    logging:
      console_level: "INFO"
    input:

      - "This movie was great and wonderful"
      - "This was the worst and most boring film"
```

## :material-numeric-3-circle-outline: Validate, register, predict

```bash
vexeed validate configs/keyword_model.yml
vexeed register configs/keyword_model.yml
vexeed predict  configs/keyword_model.yml
```

You should see two log lines showing the (unsurprisingly correct)
predictions for the two example inputs.

## :material-arrow-up-bold: Turning this into a real model

To go from this toy example to a real model:

- Replace the keyword logic in `predict()` with your actual inference code.
- If your model has trainable weights, load or train them in `setup()`
  using `datasets["train_data"]` (see the DistilBERT and LSTM examples in
  `models/text/distilbert.py` and `models/text/lstm.py` for two different
  approaches — one loading pretrained weights, one training from scratch).
- If you want [coverage-guided fuzzing](../campaigns/model_fuzzing.md) to
  work, make `predict()` return real intermediate-layer values under
  `activations` whenever `params["return_activations"]` is true. See
  [Activation shape](../architecture/model_integration.md#activation-shape).
- If you want [SHAP explanations](../streamlit-and-visualizations/shap_explanations.md),
  expose a `tokenizer` attribute on your model object.

## :material-map-marker-path: Next steps

- [Model Integration](../architecture/model_integration.md) — the full
  interface reference.
- [Model Registration](../campaigns/model_registration.md) — dependency and
  Docker image handling in detail.
- [Coverage-Guided Fuzzing](../campaigns/model_fuzzing.md) — once your model
  returns activations, run a real fuzzing campaign against it.