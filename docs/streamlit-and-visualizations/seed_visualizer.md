---
icon: material/sprout-outline
---

# Seed Visualizer

The **Seed Visualizer** page, labelled **Error Candidates** in the dashboard,
helps you inspect inputs for which the campaign oracle detected unexpected
model behaviour.

It reconstructs the mutation lineage of a selected candidate, highlights text
changes, displays prediction and confidence information, and supports marking
candidates as favourites.

![Seed Visualizer screenshot](../assets/streamlit/seed-viz.jpg)

## :material-play-circle-outline: Before you begin

1. Open **Overview** in the Streamlit dashboard.
2. Select and load a completed run.
3. Open **Error Candidates** from the Streamlit navigation.

The selected run must contain:

```text
defectcorpus/defectcorpus.csv
```

!!! warning
    If the defect corpus is empty, the page displays
    `No potential defects found in this campaign.`

## :material-filter-outline: Filtering error candidates

The controls at the top of the page narrow the set of displayed candidates.

| Control | Description |
|---|---|
| Mutation-type filter | Shows only candidates created by selected mutation types. |
| Select All | Selects every available mutation type. |
| Clear | Clears the mutation-type filter. No candidates are shown until a type is selected again. |
| Show favourites only | Shows only candidates marked as favourites. |
| Candidate selector | Selects the candidate to inspect. |

Mutation types are derived from the final segment of the recorded mutation
label. For example:

```text
TargetedTextMutation-Paraphrase
```

is displayed as:

```text
paraphrase
```

## :material-star-outline: Managing favourites

The page supports two levels of favourite management:

- **Add to favourites (session)** changes the current Streamlit session only.
- **Remove from favourites (session)** removes the current session flag.
- **Sync favourites with MLflow** writes favourite selections back to MLflow.

The persisted file is:

```text
defectcorpus/defectcorpus.csv
```

!!! warning
    Syncing favourites overwrites the defect-corpus CSV artifact for the
    selected run. Use this action only when you want to persist review state.

## :material-source-branch: Mutation history

The central panel reconstructs the mutation chain of the selected error
candidate.

A typical chain contains:

1. **Original** — the unmodified input.
2. **Intermediate Step** — stored mutation-history snapshots.
3. **Before Last Mutation** — the direct parent of the final candidate.
4. **Defect** — the final mutated input that triggered the oracle.

Each step card shows:

- the text at that point in the chain;
- the model prediction;
- the prediction confidence;
- a word-level difference from the preceding step; and
- the mutation operator applied between two steps.

Removed text is shown in red with strikethrough formatting. Inserted text is
shown in green.

??? tip "Viewing long text changes"
    Long unchanged sections are collapsed by default. Click an expandable card
    to show the complete text difference or full text.

## :material-chart-line: Confidence trajectory

When confidence values are available for all displayed steps, the page renders
a confidence trajectory chart.

The connector between two cards also describes the confidence change.

| Badge | Meaning |
|---|---|
| Label Flip | The prediction changed between two adjacent steps. |
| High Δ | Absolute confidence change is greater than `0.3`. |
| Mid Δ | Absolute confidence change is greater than `0.1`. |
| Low Δ | Absolute confidence change is at most `0.1`. |

!!! info
    Intermediate history snapshots may not contain stored prediction values.
    Use **Compute missing confidences** to score those steps using the
    registered model container.

## :material-history: Configuring stored history depth

The available mutation history depends on `seed_pool.history_depth`.

```yaml
seed_pool:
  history_depth: 10
```

A larger history depth retains more intermediate text and mutation information
for later analysis.

!!! warning
    With `history_depth: 1`, only the final mutation step is retained. Earlier
    mutation steps cannot be reconstructed after the campaign finishes.

## :material-chart-timeline-variant-shimmer: SHAP explanations

The bottom of the Seed Visualizer contains the SHAP section. It compares
token-level explanations for:

- the text before the final mutation; and
- the final defect text.

See [SHAP Explanations](shap_explanations.md) for details.