---
icon: material/dna
---

# Mutation Catalog

A **mutation** takes one input and produces a changed variant of it. This
page lists every built-in mutation, what it actually does to a sentence, and
when you might want to use (or avoid) it. For the underlying mechanics of how
mutations are selected and applied each iteration, see
[The Fuzzing Loop](../architecture/fuzzing_loop.md#creating-child-seeds).

!!! info "These are the built-in *text* mutations"
    Every mutation catalogued on this page operates on text, because the
    bundled IMDB example is a text-classification dataset. The mutation
    abstraction itself is **not** text-specific: `type: rule` and `type: LLM`
    are just two implementations registered in the same `mutation` registry
    described in
    [Strategy System and Extensions](../architecture/strategy_system.md#strategy-categories).
    A campaign fuzzing tabular, numeric, image, or other columnar data works
    exactly the same way, as long as a mutation implementation exists for
    that data shape — see
    [Beyond text](#beyond-text-mutations-for-other-modalities) below.

Every mutation is configured under a campaign's `mutation_strategy.mutations`
list, with a `weight` controlling how often it is sampled relative to the
others:

```yaml
mutation_strategy:
  style: probability_based
  parallelize: true
  mutations:

    - style: delete_word

      type: rule
      weight: 1

    - style: paraphrase

      type: LLM
      model: Llama-3.1-SauerkrautLM-70b-Instruct-AWQ
      temperature: 0.2
      weight: 1

```

!!! info "Two mutation families"
    `type: rule` mutations are deterministic, fast, and run entirely on the
    host. `type: LLM` mutations call an OpenAI-compatible language-model
    endpoint and can rewrite an entire sentence; they are slower and require
    `API_KEY` in the runtime environment. Credentials are not accepted in
    `mutation_strategy.genai_client`.

## :material-cog-outline: Rule-based mutations (`type: rule`)

These mutations are implemented with the `nlpaug` library and apply one
small, local change per mutation. They never call an external service.

| `style` | What it does | Example |
|---|---|---|
| `delete_word` | Removes one random word from the text. | `"This movie was great"` → `"This movie great"` |
| `swap_word` | Swaps the order of two adjacent words. | `"This movie was great"` → `"This was movie great"` |
| `change_char` | Replaces one character in one word with a keyboard-adjacent character (simulates a typo). | `"great"` → `"greot"` |
| `swap_char` | Swaps two adjacent characters within one word. | `"great"` → `"graet"` |
| `spelling_mistake` | Replaces one word with a common real-world misspelling from a spelling-error dictionary. | `"definitely"` → `"definately"` |

!!! note
    `spelling_mistake` raises an internal error (and is automatically
    replaced by an identity backup mutation) if no word in the input has a
    known misspelling variant — this is expected on short or unusual inputs
    and is visible as an `IdentityBackupMutation` entry in the
    [Mutation Analysis](../streamlit-and-visualizations/seed_pool_analysis.md#mutation-analysis)
    dashboard tab.

## :material-robot-outline: LLM-based mutations (`type: LLM`)

Each LLM mutation asks a language model to pick one complete sentence from
the input and rewrite it in a specific style, then reconstructs the full text
by substituting that sentence back in. All of them share the same
configuration shape:

```yaml
- style: slang
  type: LLM
  model: Llama-3.1-SauerkrautLM-70b-Instruct-AWQ
  temperature: 0.2
  weight: 1
  prompt: >-
    Your custom instruction here. Use {full_text} as a placeholder
    for the complete input text.
```

If `prompt` is omitted, the built-in default paraphrase prompt is used. The
`style` field is only a label used for display and CSV/defect-corpus
grouping — the actual behaviour comes entirely from `prompt`.

| `style` (as used in the bundled configs) | Intent | Example transformation |
|---|---|---|
| `paraphrase` (default prompt) | Rewrites one sentence with different words while preserving meaning. | `"The plot was confusing."` → `"I found the storyline hard to follow."` |
| `slang` | Rewrites one sentence in casual, internet-lingo style. | `"This movie was great."` → `"This movie was straight up fire."` |
| `grammatical_error` | Introduces 3–5 realistic grammar mistakes (tense, agreement, articles, prepositions) while keeping the content intact. | `"She watched the movie yesterday."` → `"She watch the movie yesterday and was liking it."` |
| `active_passive` | Converts the sentence to the opposite voice (active ↔ passive). | `"The director filmed the scene."` → `"The scene was filmed by the director."` |
| `nominalization` | Converts key verbs/adjectives into noun-based phrasing (or the reverse if already nominalized). | `"They decided to cancel it."` → `"They made a decision to cancel it."` |

!!! warning
    LLM mutations depend on an external, potentially slow service. Set
    `mutation_strategy.genai_client.mutation_timeout` to bound how long a
    single mutation attempt may take, and enable `parallelize: true` so
    multiple LLM calls happen concurrently instead of one at a time.

## :material-shield-alert-outline: What happens when a mutation fails

Any mutation — rule-based or LLM-based — can fail: an augmenter might raise
an exception, or an LLM might return unusable output (e.g. it couldn't locate
the sentence it claimed to rewrite). When this happens, the tool substitutes
an **identity backup mutation**: the seed's resource is left unchanged, but
the failed attempt is still recorded in `mutation_errors/mutation_errors.json`
and counted toward that seed's mutation total.

This means a campaign never crashes because of one bad LLM response or a
rare augmentation failure — it simply treats that attempt as "no change" and
continues.

## :material-table-large: Beyond text: mutations for other modalities

Nothing about the fuzzing loop, the seed pool, or the container protocol
assumes text. [Host and Container Communication](../architecture/host_container_communication.md)
transports any Arrow/pickle-safe value — strings, numbers, booleans, lists,
dicts, image bytes, or NumPy arrays — and the built-in `ColumnarResource`
already supports a scalar value, a list of values, or a dict of named
columns (see
[Input resources](../architecture/model_integration.md#input-resources)).

To fuzz a tabular dataset — for example a churn-prediction model over numeric
and categorical columns — you would typically:

1. Keep using `ColumnarResource` if your model input is a scalar, a list, or
   a dict of columns; most tabular data needs no new resource type at all.
2. Implement one or more mutations appropriate for that data instead of the
   text-specific `nlpaug`/LLM mutations above — for example, perturbing a
   numeric column within a plausible range, flipping a categorical value, or
   jittering one feature of a row.
3. Register the new mutation with `@mutation.register("your_key")` and use it
   under `mutation_strategy.mutations` exactly like any built-in mutation.

See [Write a Custom Strategy](../tutorials/custom_strategy.md) for the full,
step-by-step version of this pattern. It is illustrated with a text example
for simplicity, but every step applies unchanged to any other data modality.

## :material-puzzle-outline: Adding your own mutation

The built-in list is not exhaustive by design. If you need a transformation
that isn't covered here — including one for an entirely different data
modality — see the [Write a Custom Strategy](../tutorials/custom_strategy.md)
tutorial, which walks through implementing and registering a new `mutation`
strategy from scratch.

## :material-map-marker-path: See also

- [The Fuzzing Loop](../architecture/fuzzing_loop.md) — how mutations are
  sampled and applied each iteration.
- [Strategy System and Extensions](../architecture/strategy_system.md) — the
  registry mechanism that resolves `type: rule` / `type: LLM` / custom types.
- [Model Fuzzing](../campaigns/model_fuzzing.md) and
  [Best-of-N Testing](../campaigns/best_of_n.md) — mutation strategy
  configuration in context.
