---
icon: material/database-search-outline
---

# Stores Browser

The **Stores Browser** page provides a read-only overview of versioned artifacts
managed by the tool.

It displays entries from the three persistent stores:

- data artifacts;
- OCI/Docker container images; and
- registered model artifacts.

## :material-filter-outline: Filtering store entries

The sidebar contains two filters.

| Filter | Description |
|---|---|
| Domain | Restricts records to a logical namespace. Leave blank to show all domains. |
| Search | Searches all displayed metadata columns. |

Click **Apply** to update the results. Click **Reset** to remove both filters.

## :material-database-outline: Data artifacts

The **Data Artifacts** tab lists datasets managed by the `DataStore`.

Data artifacts are versioned and content-addressed. Dataset content is commonly
stored as immutable Parquet atoms that campaigns can access through SQL queries.

## :material-package-variant-closed: Container images

The **Container Images** tab lists OCI/Docker images managed by the `OCIStore`.

These images package model dependencies and runtime environments built during
model registration.

## :material-brain: Registered models

The **Models** tab lists prepared model artifacts managed by the `ModelStore`.

Model metadata can include:

- logical model name;
- domain;
- content hash;
- parent hash for version lineage;
- storage URI; and
- registration time.

## :material-fingerprint: Metadata fields

| Column | Meaning |
|---|---|
| `name` | Logical artifact name. |
| `domain` | Namespace grouping related artifacts. |
| `hash` | Content-addressed identifier for an artifact version. |
| `parent` | Hash of the preceding version, when available. |
| `uri` | Physical artifact location, for example local storage or S3-compatible storage. |
| `registration_date` | Time at which the artifact was registered. |

!!! info
    The Stores Browser only displays artifact metadata. It does not modify,
    delete, rebuild, or download artifacts.