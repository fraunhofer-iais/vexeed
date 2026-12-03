"""Postgres session handling and SQL artifact-reference parsing."""

from __future__ import annotations

import re

from pandas import DataFrame
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlparse import parse as sqlparse
from sqlparse.sql import Identifier, Statement, Token

from vexeed.utils.env_reader import config


def get_repos(tok: Token) -> set:
    """Returns a set of all repositories referred to in the token.

    Looks for identifiers matching the format of a table within a repository
    (e.g., "repo.table", "namespace/repo.table", or "namespace/repo:tag.table").

    Args:
        tok: A token to check for repository names.

    Returns:
        A set of repository names referred to in the token.
    """
    if isinstance(tok, Statement):
        return get_artifacts_from_statement(tok)
    if isinstance(tok, Identifier):
        rgx = re.compile(r'^"((?:\w+/)?\w+(:\w+)?)"\."?\w+"?([ ]+\w+)?$')
        mtc = rgx.match(tok.value)
        if mtc is not None:
            return {mtc.group(1)}
    return set()


def get_artifacts_from_statement(statement: Statement) -> set:
    """Returns a set of all repositories referred to in a SQL statement.

    Args:
        statement: The SQL statement to parse.

    Returns:
        A set of repository names referred to in the statement.
    """
    repos = [get_repos(tok) for tok in statement.tokens]
    return set.union(*repos) if repos else set()


def get_artifacts_from_sql(sql: str) -> set:
    """Returns a set of all artifacts referred to in a query string.

    Args:
        sql: The SQL query string to parse.

    Returns:
        A set of artifact names referred to in the query.
    """
    repos = [get_artifacts_from_statement(s) for s in sqlparse(sql)]
    return set.union(*repos) if repos else set()


class Session:
    """Database session handler (encapsulates sqlalchemy session)."""

    def __init__(self) -> None:
        """Initialises the Session using the Postgres settings from the config."""
        user = config["POSTGRES_USER"]
        password = config["POSTGRES_PASSWORD"]
        host = config["POSTGRES_HOST"]
        port = config["POSTGRES_PORT"]
        database = config["POSTGRES_DB"]
        engine = create_engine(f"postgresql://{user}:{password}@{host}:{port}/{database}")
        PGSession = sessionmaker(bind=engine)
        self._session = PGSession()

    def __del__(self):
        """Closes the underlying session."""
        # Safely close the session only if it exists and has been initialized
        session = getattr(self, "_session", None)
        if session is not None:
            try:
                session.close()
            except Exception:
                pass

    def add(self, obj):
        """Adds an object to the current session.

        Args:
            obj: The object to add to the session.
        """
        self._session.add(obj)

    def commit(self):
        """Commits the current transaction."""
        self._session.commit()

    def rollback(self):
        """Rolls back the current transaction."""
        self._session.rollback()

    @property
    def engine(self):
        """Returns the underlying database engine bound to the session."""
        return self._session.get_bind()

    def create_schema(self, name: str) -> None:
        """Creates a database schema if it does not already exist.

        Args:
            name: The name of the schema to create.
        """
        try:
            self._session.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{name}";'))
            self._session.commit()
        except OperationalError as e:
            print(f"Error creating schema: {e}")
            self._session.rollback()

    def run_sql(self, query: str) -> DataFrame | None:
        """Runs an SQL query and returns the result as a DataFrame.

        Args:
            query: The SQL query string to execute.

        Returns:
            A pandas DataFrame containing the query results.
        """
        result = self._session.execute(text(query))
        return DataFrame(result.fetchall(), columns=result.keys())
