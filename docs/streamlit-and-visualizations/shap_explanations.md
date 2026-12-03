---
icon: material/chart-timeline-variant-shimmer
---

# SHAP Explanations

The SHAP section of the **Seed Visualizer** explains how tokens influence a
selected model class before and after the final mutation of an error candidate.

It uses **per-class attribution**: each token value describes how much that
token raises or lowers the selected class's own logit.

![SHAP Explanations screenshot](../assets/streamlit/shap-explanations.jpg)

## :material-information-outline: Explanation contents

For both the pre-mutation and post-mutation text, the visualization contains:

- the predicted class and confidence;
- logits and softmax probabilities for every output class;
- a logit ledger;
- a diverging chart of important tokens; and
- highlighted full text with token-level contributions.

The logit ledger follows:

```text
base value + effect of all tokens = selected class logit
```

| Colour | Meaning |
|---|---|
| Coral red | The token raises the selected class's logit. |
| Cyan | The token lowers the selected class's logit. |

!!! info
    The explained class does not have to be the predicted class. You can use
    the class selector to inspect why the model favoured or rejected any
    available output class.

## :material-format-list-bulleted: Selecting a class

Use **Explain class** to choose the class whose token contributions should be
displayed.

For a binary sentiment classifier, available classes may be:

```text
NEGATIVE
POSITIVE
```

The model prediction is computed independently from the selected explanation
class:

```text
prediction = argmax(logits)
confidence = softmax(logits)[prediction]
```

A token can affect several class logits differently. For example, a token may
raise the `POSITIVE` logit while also raising or lowering the `NEGATIVE` logit.

## :material-database-arrow-down-outline: Loading SHAP values

When **Load Shapley Values** is selected, the dashboard first tries to load
precomputed SHAP artifacts from MLflow:

```text
shap_values/
├── <seed-index>_prev.joblib
└── <seed-index>_curr.joblib
```

If precomputed values are unavailable, the dashboard attempts to:

1. start the registered model container;
2. access the model tokenizer;
3. compute SHAP values for the selected texts; and
4. render the explanation directly.

!!! warning
    On-demand SHAP computation can take significant time for long inputs or
    large language models. It requires a model container that supports
    prediction and tokenization.

## :material-console-line: Precomputing SHAP artifacts

Use the included SHAP utility to compute explanations for all error candidates
in a completed run:

```bash
python streamlit_visualization/shapley.py --run-id <mlflow_run_id>
```

Alternatively, select a run interactively:

```bash
python streamlit_visualization/shapley.py --experiment Fuzzing
```

The utility performs the following steps:

1. Downloads `defectcorpus/defectcorpus.csv`.
2. Starts the registered model container.
3. Computes SHAP values for `Mutated_From` and `Current_Text`.
4. Stores one pair of files per defect candidate.
5. Uploads the files to MLflow under `shap_values/`.

!!! tip
    Precompute SHAP artifacts when a campaign will be reviewed repeatedly.
    This avoids recomputing explanations every time the dashboard is opened.

## :material-alert-outline: Model requirements

For reliable SHAP explanations, the model should provide:

- a tokenizer exposed through the model object; and
- raw logits through prediction requests with `return_logits: true`.

When raw logits are unavailable, the utility can derive binary logits from
confidence probabilities.

!!! warning
    The probability-to-logit fallback is intended primarily for binary
    classification. Raw model logits are preferable, especially for multiclass
    models.