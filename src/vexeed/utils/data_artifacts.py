"""Data artifact loading and table parsing for MLflow model pipelines.

This module provides abstractions for loading, parsing, and managing structured
data artifacts used in ML pipelines. It supports multiple file formats, multi-level
column headers, SQL-based queries, and configurable preprocessing operations.
"""

import hashlib
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from copy import deepcopy
from enum import IntEnum
from typing import Literal

import pandas as pd
from pydantic import Field, field_validator, model_validator

from vexeed.store.sql.duckdb import drop_temptable, temptable_from_df
from vexeed.store.sql.metadata import DataArtifactMD
from vexeed.utils.df_range import get_all_columns
from vexeed.utils.env_reader import config
from vexeed.utils.helper import PATTERNS, find_matching, replace_matching
from vexeed.utils.operations import apply
from vexeed.utils.strict_model import StrictSpec

SUPPORTED_DATAFORMATS = {"tabular": ["csv", "excel", "parquet"]}
DATA_LOADER = {
    "csv": pd.read_csv,
    "xlsx": pd.read_excel,
    "excel": pd.read_excel,
    "parquet": pd.read_parquet,
}


def get_loader(format: str) -> Callable:
    """Returns the appropriate pandas reader for a given file format.

    Args:
        format: The format for which to get the loader.

    Returns:
        Callable: The data loader function corresponding to the format.
    """
    loader = DATA_LOADER.get(format)
    if loader is None:
        raise RuntimeError(f"get_loader - failed to find data loader for {format}")
    return loader


class DataType(IntEnum):
    """Modality of a data artifact."""

    TABLE = 0
    IMAGE = 1


class DataArtifact(ABC):
    """Represents a data artifact (a set of associated data atoms, e.g., a collection of tables)."""

    # ── Shared Specs ───────────────────────────────────────────────────

    class TableOperationSpec(StrictSpec):
        """Specification for a single preprocessing operation applied to a table."""

        model_config = {"extra": "allow"}
        type: str = Field(min_length=1)

    class TableHeaderSpec(StrictSpec):
        """Specification for how to interpret a single header row in a source file."""

        row_index: int = Field(ge=0)
        selected_columns: list[str] | None = None
        renamed_columns: dict[str, str] | None = None
        droplevel: bool = False

    class TableSourceSpec(StrictSpec):
        """Specification for a single data source file."""

        path: str = Field(min_length=1)
        headers: list["DataArtifact.TableHeaderSpec"] | None = None
        operations: list["DataArtifact.TableOperationSpec"] | None = None
        format: Literal["csv", "excel", "parquet"] | None = None

        @model_validator(mode="after")
        def validate_file_format(self):
            """Ensures the file format is supported, inferring it from the path if unset."""
            import os

            supported = set(SUPPORTED_DATAFORMATS["tabular"])

            _, ext = os.path.splitext(self.path)
            inferred = ext[1:].lower()

            if self.format is not None:
                if self.format not in supported:
                    raise ValueError(
                        f"Invalid or unsupported tabular dataformat '{self.format}'. "
                        f"Supported: {sorted(supported)}"
                    )
                if inferred and self.format != inferred:
                    raise ValueError(
                        f"Specified format '{self.format}' does not match format '{inferred}' "
                        f"inferred from path '{self.path}'."
                    )
                return self

            if not inferred:
                raise ValueError(
                    f"Could not infer file format from path '{self.path}' (no extension) "
                    "and no 'format' was specified."
                )

            if inferred not in supported:
                raise ValueError(
                    f"Invalid or unsupported tabular dataformat '{inferred}' inferred from path "
                    f"'{self.path}'. Supported: {sorted(supported)}"
                )

            self.format = inferred  # type: ignore
            return self

    class TableSpec(StrictSpec):
        """Specification for a single named table extracted from a source."""

        name: str = Field(min_length=1)
        source: int = Field(ge=0)
        columns: str | None = None
        operations: list["DataArtifact.TableOperationSpec"] | None = None

        @field_validator("name")
        @classmethod
        def validate_table_name(cls, v: str) -> str:
            """Ensures the table name matches the allowed name pattern."""
            if re.match(PATTERNS["name"], v) is None:
                raise ValueError(f"Invalid table name '{v}'")
            return v

    class Spec(StrictSpec):
        """Base specification for parsing a data artifact."""

        modality: Literal["tabular"]
        name: str = Field(min_length=1)
        domain: str = Field(default="", description="Domain namespace for the artifact.")
        prefix: str | None = None
        tag: str | None = None

        @model_validator(mode="before")
        @classmethod
        def parse_name_and_set_defaults(cls, data):
            """Parses UUID fields from the combined name string and fills in defaults."""
            from vexeed.utils.helper import set_uuid

            if isinstance(data, dict):
                set_uuid(
                    data,
                    domain=data.get("domain", config.get("DOMAIN", "localhost")),
                    prefix=data.get("prefix", ""),
                    tag=data.get("tag"),
                )
            return data

        @field_validator("name")
        @classmethod
        def validate_name(cls, v: str) -> str:
            """Ensures the artifact name matches the allowed name pattern."""
            if not re.match(f"^{PATTERNS['name']}$", v):
                raise ValueError(f"Invalid name: '{v}'")
            return v

        @field_validator("domain")
        @classmethod
        def validate_domain(cls, domain: str) -> str:
            """Ensures the domain is empty or a valid dot-separated domain."""
            if len(domain) > 0:
                if re.match(f"^{PATTERNS['domain']}$", domain) is None or [
                    s for s in domain.split(".") if s == ""
                ]:
                    raise ValueError("Invalid domain.")
            return domain

        @field_validator("tag")
        @classmethod
        def validate_tag(cls, tag):
            """Ensures the tag, if given, matches the allowed tag pattern."""
            if tag is not None and re.match(f"^{PATTERNS['tag']}$", tag) is None:
                raise ValueError("Invalid tag format.")
            return tag

        @field_validator("prefix")
        @classmethod
        def validate_prefix(cls, prefix):
            """Ensures the prefix, if given, is a valid slash-separated path."""
            if prefix and (
                re.match(f"^{PATTERNS['prefix']}$", prefix) is None
                or any(s == "" for s in prefix.split("/"))
            ):
                raise ValueError("Invalid prefix format.")
            return prefix

    # ── Implementation ─────────────────────────────────────────────────

    def __init__(self, spec: "DataArtifact.Spec") -> None:
        """Initialises the DataArtifact.

        Args:
            spec (DataArtifact.Spec): Validated artifact specification.
        """
        self._metadata = DataArtifactMD(domain=spec.domain, name=spec.name, hash="")
        self._tag = spec.tag
        self._atoms = None
        self._subfolder = None

    @staticmethod
    def __get_hash__(data: bytes) -> str:
        """Calculate the SHA-256 hash of the given data."""
        hash = hashlib.sha256()
        hash.update(data)
        return hash.hexdigest()

    @property
    def metadata(self) -> DataArtifactMD:
        """A copy of the artifact's metadata record."""
        return deepcopy(self._metadata)

    @metadata.setter
    def metadata(self, md: DataArtifactMD):
        self._metadata = deepcopy(md)

    @property
    def subfolder(self) -> str:
        """The store subfolder for this artifact's data atoms."""
        assert isinstance(self._subfolder, str) and self._subfolder, "Invalid subfolder"
        return self._subfolder

    @property
    def uuid(self) -> dict[str, str]:
        """The identifying ``name``, ``hash`` and ``domain`` of the artifact."""
        return {
            "name": self._metadata.name,
            "hash": self._metadata.hash,
            "domain": self._metadata.domain,
        }

    @property
    def tag(self) -> str | None:
        """The optional tag of the artifact."""
        return self._tag

    @abstractmethod
    def load(self, spec) -> None:
        """Load the data artifact into memory and calculate its SHA-256 hash value."""

    def atoms(self) -> Iterator[tuple[str, str, bytes]]:
        """Return the hash, name and content of each data atom."""
        assert isinstance(self._atoms, dict), "Artifact has not been instantiated."
        return iter((k, *v) for k, v in self._atoms.items())


class TableSet(DataArtifact):
    """Represents a set of data tables parsed from one or more source files."""

    class Spec(DataArtifact.Spec):
        """Full specification for parsing a tabular data artifact."""

        sources: list[DataArtifact.TableSourceSpec] = Field(min_length=1)
        tables: list[DataArtifact.TableSpec] = Field(min_length=1)

        @model_validator(mode="after")
        def validate_table_source_indices(self):
            """Ensures every table references an existing source index."""
            n_sources = len(self.sources)
            bad = [t.source for t in self.tables if t.source >= n_sources]
            if bad:
                raise ValueError(
                    f"Out-of-bounds source index in 'tables' for tableset '{self.name}': {bad} "
                    f"(n_sources={n_sources})"
                )
            return self

    def __init__(self, spec: "TableSet.Spec") -> None:
        """Initialises the TableSet.

        Args:
            spec (TableSet.Spec): Validated table set specification.
        """
        super().__init__(spec)
        self._metadata.type = DataType.TABLE
        self._subfolder = "tables"

    def __file_to_df__(self, spec: DataArtifact.TableSourceSpec) -> pd.DataFrame:
        """Read a data file and return it as a DataFrame."""
        data_loader = get_loader(spec.format)  # type: ignore
        if spec.headers is None:
            return data_loader(spec.path)

        df = data_loader(spec.path, header=[h.row_index for h in spec.headers])
        df = df.loc[:, get_all_columns(df.columns, spec.headers)]
        for lvl, hdr in reversed(list(enumerate(spec.headers))):
            if hdr.renamed_columns is not None:
                lvl_names = [c[lvl] for c in df.columns]
                columns = replace_matching(lvl_names, hdr.renamed_columns)
                df.rename(level=lvl, columns=columns, inplace=True)
            if hdr.droplevel:
                df = df.droplevel(lvl, axis=1)
        return df

    def __preprocess_df__(
        self, df: pd.DataFrame, operations: list[DataArtifact.TableOperationSpec]
    ) -> pd.DataFrame:
        """Apply preprocessing operations to a DataFrame."""
        for operation in operations:
            df = apply(operation)(df)
        return df

    def __add_table__(self, name: str, df: pd.DataFrame) -> None:
        """Add a single table to the artifact."""
        if re.match(PATTERNS["name"], name) is None:
            raise ValueError(f"Invalid table name '{name}'")
        if name in [a[0] for a in self._atoms.values()]:
            raise ValueError(f"Table with name '{name}' already exists")
        table_data = df.to_parquet()
        hashval = DataArtifact.__get_hash__(table_data)
        self._atoms[hashval] = (name, table_data)

    def __add_tables__(self, df: pd.DataFrame, table_specs: list[DataArtifact.TableSpec]) -> None:
        """Add multiple tables to the artifact based on specs."""
        for spec in table_specs:
            table_name = spec.name
            if spec.columns is None:
                if spec.operations is not None:
                    self.__preprocess_df__(df, spec.operations)
                self.__add_table__(table_name, df)
                continue

            pattern = spec.columns
            cols = find_matching(df.columns, pattern)

            if not isinstance(cols[0], tuple):
                subdf = df[cols]
                if spec.operations is not None:
                    self.__preprocess_df__(subdf, spec.operations)
                self.__add_table__(table_name, subdf)
                continue

            names = set(c[0:-1] for c in cols)
            for name in names:
                subdf_cols = [c[-1] for c in df.columns if c[0:-1] == name]
                subdf = pd.DataFrame()
                subdf[subdf_cols] = df[name]
                if spec.operations is not None:
                    subdf = self.__preprocess_df__(subdf, spec.operations)
                table_name = re.sub(pattern, spec.name, "/".join([*name, subdf_cols[0]]))
                self.__add_table__(table_name, subdf)

    def load(self, spec: "TableSet.Spec") -> None:
        """Load the data artifact into memory and calculate its SHA-256 hash."""
        if self._atoms is not None:
            print(f"{self.__class__.__name__}.load() - table has already been loaded.")
            return
        self._atoms = dict()
        for idx, source_spec in enumerate(spec.sources):
            df = self.__file_to_df__(source_spec)

            if source_spec.operations is not None:
                df = self.__preprocess_df__(df, source_spec.operations)

            table_specs = [t for t in spec.tables if t.source == idx]
            self.__add_tables__(df, table_specs)
            temptable_from_df(df, f"source_table_{idx}")

        for idx in range(len(spec.sources)):
            drop_temptable(f"source_table_{idx}")

        atom_hashes = sorted(self._atoms.keys())
        hash = hashlib.sha256()
        for h in atom_hashes:
            hash.update(h.encode())
            hash.update(self._atoms[h][0].encode())
        self._metadata.hash = hash.hexdigest()
