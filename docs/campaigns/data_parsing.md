---
icon: material/table-arrow-right
---

# Data Parsing

The data parsing campaign turns source files into versioned data artifacts.

It is the boundary between raw input files and the rest of the tool.
After parsing, registration and testing campaigns no longer need to know where
the original data file is stored. They access the registered tables through SQL
queries instead.

## :material-file-import-outline: Source data

A parsing configuration declares one or more source files. The current parser
supports tabular data from CSV, Excel, and Parquet files.

Each source can produce one or more named tables. These tables become available
to downstream campaigns through the data store.

```yaml
parsing:

  - logging:
      console_level: INFO
    artifact:
      name: IMDB
      modality: tabular
      sources:

        - path: /data/dataset/IMDB.parquet

      tables:

        - name: development_set

          source: 0
```

In this example, the Parquet source becomes the table
`IMDB.development_set`.

## :material-database-search-outline: Using parsed data

Later campaigns refer to registered tables with SQL.

```sql
SELECT review
FROM IMDB.development_set
WHERE set = 'train'
```

The tool resolves the table reference to the stored Parquet artifact.
Campaign configurations therefore remain independent of the original source
path.

## :material-source-branch: Versioning

Every parsed artifact has an identity based on its content and metadata.

If the same artifact is parsed again without changes, the tool reuses the
existing stored version. If the data changes, a new version is created and
linked to the previously registered version.

This allows experiments to retain a clear relationship to the dataset version
that was used. See [Storage Architecture](../architecture/storage.md) for how
artifact identity and versioning are implemented.

!!! info
    Parsing stores data as tabular artifacts. The registered table name is the
    name used later in SQL queries, not necessarily the name of the source file.

!!! tip
    Keep file-system paths in parsing configurations only. Use SQL references
    to named artifacts everywhere else.

!!! tip "Using your own dataset"
    This page assumes a dataset shaped like the bundled IMDB example. See
    [Bring Your Own Dataset](../tutorials/bring_your_own_dataset.md) for the
    general contract a dataset must satisfy (input column, label column,
    optional train/test split column) and common pitfalls when adapting it.

!!! success "Next step"
    Once your data is parsed, continue to
    [Model Registration](model_registration.md) to prepare a model that uses
    it.
