---
icon: material/package-variant-closed
---

# Model Registration

Model registration prepares a model for prediction and testing campaigns.

The campaign packages the model code and its dependencies, runs the model inside
a Docker container, and stores the prepared model as a versioned artifact.

A registered model can later be loaded by its configured name from prediction,
fuzzing, and Best-of-N campaigns.

## :material-code-braces: Model implementation

The configured model module must contain exactly one model class.

That class provides the [interface](../architecture/model_integration.md)
between the tool and the model:

```python
class MyModel(BaseModel):
    def setup(self, datasets, params):
        pass

    def predict(self, input_data, params):
        pass

    def get_signature(self):
        pass
```

`setup()` prepares the model. It may load existing weights, train a model,
evaluate it, or perform any combination of those tasks.

`predict()` receives one input or a batch of inputs and returns predictions and
confidence probabilities. It may also return logits and activations.

`get_signature()` returns the model's MLflow signature.

!!! warning
    The main model file must define exactly one class. Put helper classes in
    separate files and declare those files as local dependencies.

!!! tip "First time implementing a model?"
    [Bring Your Own Model](../tutorials/bring_your_own_model.md) walks through
    a minimal, dependency-free model class end-to-end — from writing the
    three required methods to registering and predicting with it.

## :material-database-outline: Training and evaluation data

Registration can retrieve training, validation, and test data from the
[data store](../architecture/storage.md).

The tool executes the configured SQL queries, transfers the resulting
columns to the registration container, and passes them to `setup()`.

```yaml
train_data:
  input_data:
    type: sql
    value: |
      SELECT review
      FROM IMDB.development_set
      WHERE set = 'train'
  label_data:
    type: sql
    value: |
      SELECT sentiment
      FROM IMDB.development_set
      WHERE set = 'train'
```

The model receives each split as input columns and label columns. A model may
ignore splits it does not need.

## :material-docker: Dependencies and image creation

The registration configuration declares external Python packages and local
source dependencies.

```yaml
model:
  name: IMDB/LSTM
  module: models/text/lstm.py
  dependencies:
    external:

      - mlflow
      - scikit-learn

      - torch
      - pyarrow

    local:

      - models/text/base_model.py
      - models/text/lstm_utils.py

```

The tool generates a Dockerfile from the configured base image and the
declared dependencies.

Before building an image, it checks whether an equivalent generated Dockerfile
has already been used, as described in
[Storage Architecture](../architecture/storage.md). If so, the corresponding
stored image can be reused.

!!! tip
    Image reuse avoids rebuilding unchanged model environments and can greatly
    reduce registration time.

## :material-chart-box-outline: Registration results

After setup succeeds, the container stores:

- the prepared model object;
- its model signature; and
- optional metrics returned by `setup()`.

The host stores these artifacts in the model store and logs registration
metadata and evaluation metrics to MLflow.

A pre-trained model may only load weights during registration. A model trained
from scratch usually requires `train_data`.

!!! success "Next step"
    Continue to [Model Prediction](model_prediction.md) to sanity-check the
    registered model.