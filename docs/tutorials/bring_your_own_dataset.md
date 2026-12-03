---
icon: material/database-plus-outline
---

# Tutorial: Bring Your Own Dataset

This tutorial explains the general contract a dataset must satisfy to work
with **vexeed**, then walks through adapting the bundled IMDB example to a
dataset of your own. The contract itself is not specific to text — it
applies equally to any tabular dataset (numeric, categorical, mixed columns,
or columns containing image data), as long as matching mutation and resource
strategies exist for that data. See
[Mutation Catalog — Beyond text](../concepts/mutation_catalog.md#beyond-text-mutations-for-other-modalities)
for what that means in practice.

If you just want to understand what parsing *does* conceptually, read
[Data Parsing](../campaigns/data_parsing.md) first. This page focuses on the
practical shape your data needs to have.

## :material-format-list-checks: The contract

Everything downstream of parsing — registration, prediction, fuzzing,
Best-of-N — refers to data through **SQL queries against parsed tables**,
never through file paths. For that to work, your source file needs to
satisfy a few requirements:

1. **A tabular format.** Currently CSV, Excel, or Parquet (`modality: tabular`).
2. **One column with the model input.** For the bundled text example this is
   a single string column (e.g. `review`), but it can be any tabular value
   your model's `predict()` accepts — a number, a category code, or a
   dict-shaped record covering several feature columns — as long as a
   matching `Resource` and mutation strategy exist for it. See
   [Model Integration](../architecture/model_integration.md#input-resources).
3. **One column with the ground-truth label.** Used to build the initial
   seed pool (only *correctly predicted* inputs become seeds) and to check
   the metamorphic oracle later. Labels must be the exact strings your
   model's `predict()` returns (e.g. `"positive"` / `"negative"`).
4. **(Recommended) A split column.** If you want [Model Registration](../campaigns/model_registration.md)
   to train and evaluate automatically, add a column such as `set` with
   values like `"train"` / `"test"`, so `train_data`/`test_data` queries can
   filter on it.

!!! info
    Nothing forces you to use these exact column names — they're just
    referenced consistently by name in your own SQL. `review`, `sentiment`,
    and `set` are simply the names used by the bundled IMDB example.

## :material-numeric-1-circle-outline: Prepare the source file

Create a single Parquet, CSV, or Excel file with at least the input and
label columns:

| review | sentiment | set |
|---|---|---|
| "A truly wonderful film." | positive | train |
| "I fell asleep halfway through." | negative | train |
| "Would not watch again." | negative | test |
| ... | ... | ... |

Place it somewhere on the host filesystem, e.g. `/home/<you>/MyDataset/data.parquet`.

## :material-numeric-2-circle-outline: Mount the directory into containers

Model registration and prediction run inside Docker containers, which only
see directories explicitly listed as read-only volumes. Add the directory to:

```text
docker/readonly_volumes
```

```text
/home/<you>/MyDataset
```

See [Mounting datasets into containers](../get-started/configuration.md#mounting-datasets-into-containers).

## :material-numeric-3-circle-outline: Write the parsing config

Add a `parsing` section to your campaign YAML:

```yaml
parsing:

  - logging:
      console_level: "INFO"
    artifact:
      name: "MyDataset"
      modality: "tabular"
      sources:

        - path: "/home/${USERNAME}/MyDataset/data.parquet"

      tables:

        - name: "development_set"

          source: 0
```

This registers the parsed file as the table `MyDataset.development_set`.
Run it with:

```bash
vexeed parse configs/my_dataset.yml
```

## :material-numeric-4-circle-outline: Reference it from other campaigns

Every later campaign refers to the table with plain SQL:

```yaml
registration:

  - model:

      name: "MyDataset/MyModel"
      module: "models/text/my_model.py"
    train_data:
      input_data:
        type: "sql"
        value: |
          SELECT review FROM "MyDataset"."development_set"
          WHERE set = 'train'
      label_data:
        type: "sql"
        value: |
          SELECT sentiment FROM "MyDataset"."development_set"
          WHERE set = 'train'
    test_data:
      input_data:
        type: "sql"
        value: |
          SELECT review FROM "MyDataset"."development_set"
          WHERE set = 'test'
      label_data:
        type: "sql"
        value: |
          SELECT sentiment FROM "MyDataset"."development_set"
          WHERE set = 'test'
```

The same pattern applies to `bestOfN.data_spec`, `fuzzing.seed_pool.data_spec`,
and any coverage `initialization_data`.

!!! tip
    A single SQL query must return exactly one column. If you need to
    combine columns from multiple queries (e.g. an input and a separate
    metadata column), most `DataSpec` fields accept either one query or a
    **list** of queries, concatenated column-wise — but all queries in the
    list must return the same number of rows.

## :material-source-branch: Versioning behaviour

If you parse the same file again unchanged, the tool detects that nothing
changed and reuses the existing artifact version. If the file's content
changes, a new version is created and linked to the previous one as its
parent — so old campaign runs still resolve to the exact data they used. See
[Versioning](../campaigns/data_parsing.md#versioning).

## :material-alert-outline: Common pitfalls

| Symptom | Likely cause |
|---|---|
| Model container can't find the file at all | Directory not added to `docker/readonly_volumes` — see [Troubleshooting](../reference/troubleshooting.md). |
| Almost no seeds end up in the initial pool | Very few rows are *correctly predicted* by the model — check [Initial seed pool](../campaigns/model_fuzzing.md#initial-seed-pool) requires correct predictions before a row becomes a seed. |
| `resolve_tables` / SQL error when running a campaign | Table name in your SQL doesn't match `name` / `domain` used during parsing, or the file wasn't parsed yet. Run `vexeed parse` before anything else. |
| Row count mismatch error | Your `input_data` and `label_data` queries returned different numbers of rows — check `WHERE` clauses are identical. |

## :material-map-marker-path: Next steps

- [Bring Your Own Model](bring_your_own_model.md) — register a model against
  your new dataset.
- [Data Parsing](../campaigns/data_parsing.md) — full campaign reference.
- [Storage Architecture](../architecture/storage.md) — how parsed data is
  stored and versioned internally.
