"""Markdown listing of all entries in the artifact stores."""

from __future__ import annotations

from sqlalchemy import select

from vexeed.store.base import DataStore, ModelStore, OCIStore


def fetch_all(store, domain):
    """Fetches all rows from the given store, optionally filtered by domain.

    Args:
        store: A store instance that exposes ``_objectType`` and ``_dbsession``.
        domain: If provided, filters to rows matching this domain. Pass None for all rows.

    Returns:
        tuple[list[str], list[dict]]: Column names and list of row dictionaries.
    """
    obj_type = store._objectType
    session = store._dbsession._session
    stmt = select(obj_type) if domain is None else select(obj_type).filter_by(domain=domain)
    rows = session.execute(stmt).scalars().all()

    columns = [c.name for c in obj_type.__table__.columns]
    data = []
    for r in rows:
        data.append({col: getattr(r, col, None) for col in columns})
    return columns, data


def to_markdown(columns, data, title: str) -> str:
    """Renders column data as a Markdown table string.

    Args:
        columns (list[str]): Column names for table headers.
        data (list[dict]): Row dictionaries mapping column name to value.
        title (str): Heading text rendered above the table.

    Returns:
        str: A Markdown-formatted string.
    """

    def fmt(v):
        s = str(v) if v is not None else ""
        return s if len(s) <= 80 else s[:77] + "..."

    lines = []
    lines.append(f"\n### {title}\n")
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines.append(header)
    lines.append(sep)
    for row in data:
        line = "| " + " | ".join(fmt(row.get(c)) for c in columns) + " |"
        lines.append(line)
    return "\n".join(lines)


def main(domain=None):
    """Prints Markdown tables for all entries in all stores.

    Args:
        domain (str | None): If provided, filters each store to rows matching
            this domain. Defaults to None.
    """
    ds = DataStore()
    oci = OCIStore()
    ms = ModelStore()

    cols, data = fetch_all(ds, domain)
    print(to_markdown(cols, data, "DataStore (artifacts)"))

    cols, data = fetch_all(oci, domain)
    print(to_markdown(cols, data, "OCIStore (container images)"))

    cols, data = fetch_all(ms, domain)
    print(to_markdown(cols, data, "ModelStore (models)"))


if __name__ == "__main__":
    main()
