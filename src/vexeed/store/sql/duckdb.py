"""DuckDB in-memory session for querying artifact-store data."""

from __future__ import annotations

import duckdb
import pandas as pd

from vexeed.utils.helper import get_s3_config


class DuckdbSession:
    """Manages a DuckDB in-memory session for querying data from the artifact store.

    Handles S3 configuration lazily upon the first query referencing an S3 path,
    and provides utilities for creating and dropping ephemeral tables.
    """

    def __init__(self) -> None:
        """Initializes a new DuckDB connection."""
        self._duckdb = duckdb.connect()
        self._is_s3_init = False

    def get_df(self, query: str) -> pd.DataFrame:
        """Executes a SQL query and returns the results as a DataFrame.

        If the query references an S3 path and S3 has not been configured yet,
        initializes the httpfs extension and creates the S3 secret before executing.

        Args:
            query (str): SQL query to execute.

        Returns:
            pd.DataFrame: Query results as a pandas DataFrame.
        """
        if not self._is_s3_init and query.find("s3://") != -1:
            s3_conf = get_s3_config()
            self._duckdb.execute("INSTALL httpfs")
            self._duckdb.execute("LOAD httpfs")
            self._duckdb.execute(
                (
                    "CREATE SECRET artifact_store ("
                    "TYPE S3,"
                    f"KEY_ID '{s3_conf['userid']}',"
                    f"SECRET '{s3_conf['password']}',"
                    f"ENDPOINT '{s3_conf['host']}',"
                    f"USE_SSL '{s3_conf['secure']}',"
                    "URL_STYLE 'path'"
                    ");"
                )
            )
            self._is_s3_init = True
        return self._duckdb.execute(query).df()

    def temptable_from_df(self, df: pd.DataFrame, name: str) -> None:
        """Creates an ephemeral table from a DataFrame.

        Args:
            df (pd.DataFrame): DataFrame to use as the table source.
            name (str): Name to assign to the created table.
        """
        self._duckdb.sql(f"CREATE TABLE {name} AS SELECT * FROM df")

    def drop_temptable(self, name: str) -> None:
        """Drops an ephemeral table.

        Args:
            name (str): Name of the table to drop.
        """
        self._duckdb.sql(f"DROP TABLE {name}")

    def temptable_from_query(self, query: str, name: str) -> None:
        """Creates an ephemeral table from a SQL query result.

        Args:
            query (str): SQL query whose results will populate the table.
            name (str): Name to assign to the created table.
        """
        df = self.get_df(query)
        self.temptable_from_df(df, name)


# Module-level singleton
_ddbsession = DuckdbSession()


def sql_to_df(query: str) -> pd.DataFrame:
    """Returns a DataFrame as the result of a SQL query to the artifact store.

    Args:
        query (str): SQL query to execute against the artifact store.

    Returns:
        pd.DataFrame: Query results as a pandas DataFrame.
    """
    return _ddbsession.get_df(query)


def temptable_from_df(df: pd.DataFrame, name: str) -> None:
    """Registers an ephemeral table that other queries can reference.

    Args:
        df (pd.DataFrame): DataFrame to register as a temporary table.
        name (str): Name to assign to the temporary table.
    """
    _ddbsession.temptable_from_df(df, name)


def drop_temptable(name: str) -> None:
    """Drops an ephemeral table from the in-memory database.

    Args:
        name (str): Name of the temporary table to drop.
    """
    _ddbsession.drop_temptable(name)
