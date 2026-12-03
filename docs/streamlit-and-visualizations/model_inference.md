---
icon: material/flask-outline
---

# Model Inference and Mutation Chaining

The **Inference & Mutation Chaining** page is an interactive workbench for
testing a registered model after a campaign run has completed.

It lets you start from a defect-corpus input or custom text, apply manual or
LLM-generated mutations, score every step with the model, and export the final
mutation chain.

![Model Inference screenshot](../assets/streamlit/inference.jpg)

## :material-play-circle-outline: Starting a mutation chain

Select an error candidate and choose the text from which the chain should
start.

=== "Original text"

    Starts from `Original_Text`, the input before any mutations were applied.

=== "Before last mutation"

    Starts from `Mutated_From`, the direct parent of the final campaign
    mutation.

=== "Current defect text"

    Starts from `Current_Text`, the input that triggered the campaign oracle.

=== "Custom text"

    Starts from text entered manually in the dashboard.

Click **(Re)start chain** to create a new chain from the selected source.

!!! info
    The page uses the selected candidate's original ground-truth label to
    determine whether later chain steps represent prediction changes.

## :material-chart-line: Reading the chain

The chain panel displays:

- number of applied mutations;
- current prediction;
- current confidence;
- confidence change from the chain root;
- whether a label change occurred;
- a confidence trajectory chart; and
- step-by-step difference cards.

A chain step is marked as a defect when its prediction differs from the
selected candidate's ground-truth label.

| Control | Description |
|---|---|
| Undo last step | Removes the most recently appended mutation. |
| Clear chain | Returns to the selected root text. |
| Export chain | Downloads the full chain as a JSON file. |

## :material-robot-outline: LLM mutation mode

LLM mutation mode generates candidate variants of the current chain tip.

Configure the GenAI connection in the sidebar:

1. Enter an API key in the dashboard.
2. Enter the base URL of your OpenAI-compatible endpoint (required).
3. Connect to the service.
4. Select a model, temperature, and request timeout.
5. Enter a mutation instruction.
6. Choose the number of candidate variations.
7. Click **Generate candidates**.

Each generated candidate is scored by the registered model before it is shown.
You may edit a candidate before appending it to the chain.

!!! note
    LLM mutations are always applied to the last step of the active chain.

!!! warning
    Do not expose API keys in screenshots, committed configuration files, or
    shared notebooks.

## :material-pencil-outline: Manual mutation mode

Manual mutation mode lets you edit the current chain tip directly.

1. Modify the text in the editor.
2. Optionally change the mutation label shown between cards.
3. Review the difference from the previous step.
4. Click **Apply as new step**.

The dashboard immediately scores the new text and appends it to the chain.

!!! tip
    Manual mode is useful for reducing a long mutation to a smaller example,
    validating a suspected failure-inducing edit, or testing domain-specific
    changes not available in the configured mutation strategy.

## :material-docker: Model container lifecycle

The page starts the registered model container when it first needs to make a
prediction. The container is reused while the Streamlit process remains active.

Only one tool model container can be active for a user at a time.
Switching models may stop the currently active model container.

See [Host and Container Communication](../architecture/host_container_communication.md)
for implementation details.
