---
icon: material/brain
---

# Model Integration

The tool tests models through a small, stable model interface.

A model implementation is [registered](../campaigns/model_registration.md)
once and can then be loaded for ordinary
[prediction](../campaigns/model_prediction.md),
[coverage-guided fuzzing](../campaigns/model_fuzzing.md), or
[Best-of-N testing](../campaigns/best_of_n.md). The tool does
not require models to share a machine-learning library, architecture, or
training procedure.

The model only needs to prepare itself and provide predictions in the expected
result structure.

!!! tip "Prefer to learn by building?"
    [Bring Your Own Model](../tutorials/bring_your_own_model.md) implements
    this exact interface from scratch with a minimal, dependency-free model,
    then registers and predicts with it end-to-end.

## :material-code-braces: Required model methods

The main model module must define exactly one model class.

The class must implement `setup()`, `predict()`, and `get_signature()`.

```python
    class MyModel(BaseModel):
        def setup(self, datasets=None, params=None):
            # Load or train the model.
            # Optionally return evaluation metrics.
            return None

        def predict(self, input_data, params):
            return {
                "predictions": [],
                "probabilities": [],
                "logits": None,
                "activations": None,
            }

        def get_signature(self):
            # Return an MLflow ModelSignature.
            pass
```

The model class is instantiated inside the registration container. The prepared
object is pickled after `setup()` completes and is loaded again by the
prediction container.

## :material-cog-outline: Setup and registration

`setup()` is called only during model registration.

It receives an optional dictionary of configured dataset splits and a dictionary
of additional registration parameters. A model may use this method to load
pretrained weights, train from scratch, evaluate on a test set, or prepare
tokenizers and preprocessing state.

A model trained from scratch should validate that required training data is
available and raise a clear error when it is missing.

If evaluation occurs, `setup()` may return a dictionary of numeric metrics.
The tool logs those values to MLflow.

## :material-target: Prediction results

`predict()` receives one input or a batch together with prediction parameters.

It must return a dictionary containing:

- `predictions`, one label per input;
- `probabilities`, one confidence value per input;
- `logits`, either raw output values or `None`; and
- `activations`, intermediate model activations or `None`.

The prediction list and probability list must have the same length as the input
batch.

Fuzzing campaigns require activations because coverage metrics use them. A
model that supports fuzzing should therefore honour the
`return_activations` prediction parameter. See
[Coverage Metrics Explained](../concepts/coverage_metrics.md) for what those
activations are used for.

!!! warning
    If `return_activations` is requested but the model returns no usable
    activations, activation-based coverage strategies cannot operate correctly.

## :material-chart-box-outline: Activation shape

The tool accepts activations as a list of tensors or NumPy arrays.

Each entry represents one layer or activation source. The first dimension must
correspond to the number of inputs in the request batch. Remaining dimensions
describe that layer's features.

For a text classifier, one layer may have a shape similar to:

    number_of_inputs × hidden_dimension

For models with richer representations, a layer may include additional
dimensions. [Coverage strategies](strategy_system.md) operate over the
returned layer shapes.

## :material-format-list-bulleted-type: Input resources

Seed inputs are represented by immutable resource objects.

The built-in columnar resource can hold a scalar value, a list, or a dictionary
of named values. A simple text resource is transported as one field named
`value`.

    {"value": "A review to classify."}

A multi-column resource keeps named fields:

    {
        "image": image_bytes,
        "caption": "A photograph with a caption.",
    }

The resource is responsible for converting its value into a model-input row.
The container transport layer remains independent of whether the input is text,
image data, or another supported columnar value.

## :material-file-upload-outline: Transport-safe values

The tool serializes model input through Apache Arrow.

Strings, bytes, numbers, booleans, lists, and dictionaries are supported
directly. Pillow images are converted to image bytes. NumPy arrays are
serialized to bytes in a representation that preserves shape and data type.

If a project needs another resource type, implement a resource class that
returns a transport-safe row from `to_model_input()`.

!!! tip
    Keep model-specific decoding close to the model implementation. For example,
    an image model can decode transferred image bytes in its own preprocessing
    code before running inference.

## :material-text-search: Tokenization support

The prediction container exposes a tokenization endpoint when the loaded model
has a `tokenizer` attribute.

This is primarily used by
[result-analysis tooling](../streamlit-and-visualizations/shap_explanations.md)
that needs to reproduce the model's token boundaries. If a model has no
tokenizer, the endpoint is not available.

For transformer-based text models, exposing the tokenizer as an attribute on
the model object is the most reliable option.

## :material-package-variant-closed: Local dependencies

The configured main model file is copied into the container under the expected
model module name.

Helper modules must be declared as local dependencies. They are copied beside
the main model source and can be imported normally by the model code.

For example:

```yaml
model:
  name: IMDB/LSTM
  module: models/text/lstm.py
  dependencies:
    local:

      - models/text/base_model.py
      - models/text/lstm_utils.py

```

!!! warning
    Do not define helper classes in the main model module. Registration requires
    exactly one class in that file and treats additional classes as ambiguous.
    See [Troubleshooting & FAQ](../reference/troubleshooting.md#docker-and-containers)
    if you hit this error unexpectedly.