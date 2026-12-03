---
icon: material/database-outline
---

# Storage Architecture

The tool stores datasets, container images, and registered models as
versioned artifacts.

Each artifact type has its own store, but all stores share metadata handling
through the same SQL database. The metadata records artifact identity,
registration time, location, and version lineage.

Artifact content can be stored on the local filesystem or in an
S3-compatible object store.

## :material-layers-outline: Store types

The tool uses three persistent stores.

The data store manages parsed tabular datasets. The image store manages Docker
images created during model registration. The model store manages prepared
model archives that can later be loaded for prediction or testing.

These stores allow campaigns to refer to logical artifact names rather than
temporary working directories.

## :material-folder-outline: Local and object storage

When no explicit storage URI is configured, the tool uses a local
`artifacts` directory.

When S3 configuration is available, the stores use an S3-compatible backend.
This is compatible with MinIO and similar services.

The storage backend is selected when a store is created. Campaign code uses the
same store interface regardless of whether artifacts are local or remote.

!!! info
    Metadata remains managed through the SQL store even when artifact bytes are
    stored in S3.

## :material-table-large: Data artifacts

[Parsed](../campaigns/data_parsing.md) tabular data is stored as one or more
Parquet atoms.

An atom represents one named table from a data artifact. Its content hash is
used as its stored filename, allowing identical table content to be reused
without duplication.

A data artifact can contain several tables derived from the same source or from
different configured sources.

The data store also resolves SQL table references. A campaign can use a query
such as:

```sql
SELECT review, sentiment
FROM IMDB.development_set
WHERE set = 'test'
```

Before execution, the tool resolves `IMDB.development_set` to the
appropriate stored Parquet location.

!!! tip
    Use artifact table names in campaign SQL. This keeps configurations
    independent of local file paths and storage backends.

## :material-docker: Container images

[Model registration](../campaigns/model_registration.md) creates a Dockerfile
from the selected base image, declared external dependencies, and model
sources.

The image store associates the generated Dockerfile hash with the built image.
If another registration produces the same Dockerfile, the tool can load
the stored image instead of building it again.

Docker images are stored as compressed archives. Image storage can take longer
than ordinary data storage because image layers are often large.

!!! note
    Different Dockerfiles can occasionally produce the same image. The image
    store records all known buildfile hashes associated with that image to
    maximize future reuse.

## :material-brain: Model artifacts

A [registered model](../campaigns/model_registration.md) is stored as a
deterministic archive.

The archive contains the model files needed by the tool, the serialized
prepared model, its signature, and metadata that links the model to its
container image.

Archive metadata is normalized before hashing so that equivalent model content
produces stable results independent of filesystem ownership or archive creation
time.

When a new version of a model is stored, the metadata records the previous
latest version as its parent. This creates a version chain that can be followed
backward through time.

## :material-fingerprint: Dataset fingerprints and caches

Some operations require expensive initialization work, particularly coverage
bound calculation and embedding generation.

The tool creates stable fingerprints from normalized SQL queries and the
hashes of the referenced data artifacts. These fingerprints are used as cache
keys without reading the complete dataset again.

For example, [k-multisection coverage](../campaigns/model_fuzzing.md) caches
activation bounds using the model identity, input-data fingerprint, random
seed, and initialization batch size.

!!! warning
    Changing the query, referenced artifact version, model version, or relevant
    initialization settings can produce a different cache key and trigger a new
    calculation.