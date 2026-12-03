---
icon: material/state-machine
---

# Iteration State

A [fuzzing iteration](fuzzing_loop.md) produces several pieces of information
that depend on one another: a selected batch, model predictions, coverage
values, oracle scores, defect replacements, and pool writeback information.

The tool keeps this information in `FuzzingIterationState`.

Its purpose is not only to hold data. It also enforces the required order of
operations. This prevents incomplete information from being written into the
seed pool or logged as a completed iteration.

## :material-layers-outline: Information owned by an iteration

The iteration state stores the current seed batch and the indices of its parent
batches in the seed pool.

As an iteration progresses, it also stores:

- the current iteration number;
- the coverage values reported by configured coverage metrics;
- oracle scores for every seed in the current batch;
- replacement seeds used after defects are found;
- fitness values associated with those replacements; and
- the pool locations where new batches were written back.

The state object also knows whether the campaign is currently in the pre-loop
initialization phase or the main fuzzing loop.

## :material-order-bool-ascending: Why ordering matters

A fuzzing iteration must follow a specific sequence.

The tool cannot calculate coverage before the model has returned
activations. It cannot store a defect before an oracle has evaluated the
prediction. It cannot insert a batch into the pool before defective seeds have
been replaced.

The iteration state tracks these dependencies with internal control flags.
Methods assert that the previous required step has completed before allowing
the next one.

!!! info
    These assertions are intentional. They make an incorrect campaign extension
    fail early instead of silently logging incomplete data or corrupting pool
    fitness information.

## :material-play-circle-outline: Pre-loop state transitions

The pre-loop evaluates unmodified initial seeds.

During this phase, the campaign initializes the iteration number with a
negative value and provides the first seed batch to the iteration state. Each
pre-loop batch is then evaluated by the model and used to initialize coverage
and fitness information.

The pre-loop does not evaluate the oracle and does not write batches back into
the pool. For that reason, its state requirements are intentionally smaller
than those of a normal mutation iteration.

The transition to iteration number `0` marks the beginning of the main loop.

## :material-refresh: Main-loop state transitions

A normal fuzzing iteration follows this lifecycle:

1. Select parent batches from the seed pool.
2. Mutate the parent seeds to create a current child batch.
3. Replace the previous iteration's batch in the state with the new batch.
4. Advance the iteration number.
5. Send the batch to the model.
6. Write predictions and probabilities into every seed.
7. Update coverage values from returned activations.
8. Evaluate and store oracle scores.
9. Update pool fitness information for the evaluated parent batches.
10. Store defect seeds and replace them in the active batch with backups.
11. Insert the remaining active batches into the seed pool.
12. Begin the next iteration.

When the next batch is set, the state logs the completed previous iteration to
MLflow before resetting per-iteration flags.

## :material-file-chart-outline: Iteration logging

The state object logs information only after an iteration is complete.

It records coverage values, the seed batch sent to the model, oracle-hit
counts, and, when analytics are enabled, the current seed-pool state.

This delayed logging ensures that all information belongs to the same completed
iteration.

!!! note
    The final active iteration is logged when the next batch is installed. This
    is why campaign control flow must complete the state update sequence even
    when no more batches will be selected afterward.

## :material-shield-alert-outline: Defect replacement

The oracle may identify one or more seeds as defects.

The campaign stores each defective seed in the defect corpus and replaces that
active seed with a backup seed from an under-explored original resource. The
replacement happens only in the current batch.

This prevents the exact defect from receiving further mutations while allowing
the campaign to continue exploring other seeds in the batch.

After replacement, the campaign calls `replace_defected_seeds()` so the state
contains the corrected batch before pool insertion.

## :material-swap-horizontal: Pool writeback

Standard fuzzing writes mutated batches back into the seed pool. The pool
reports the destination slot indices to the iteration state.

Those indices are required by fitness functions because newly inserted batches
need fresh batch information and temporary fallback fitness values.

[Best-of-N](../campaigns/best_of_n.md) does not write mutated batches back
into its fixed pool. It still marks the writeback step as complete with no
indices so that the same iteration state lifecycle can be used.

## :material-code-braces: Extending campaign control flow

When adding a new campaign or modifying the fuzzing loop, preserve the state
sequence.

In particular:

- call `update_batch()` before advancing the iteration number;
- update coverage after model prediction;
- update oracle scores before replacing defects;
- replace defects before writing a batch into the pool; and
- record writeback completion before starting another main-loop batch.

!!! warning
    Do not bypass the iteration state by directly changing its internal fields.
    Its public methods perform ordering checks and maintain the logging
    lifecycle expected by the seed pool and fitness functions.