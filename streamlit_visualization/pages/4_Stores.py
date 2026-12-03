"""Stores Browser page: browse the data, container image and model stores."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy import select

from vexeed.store.base import DataStore, ModelStore, OCIStore

st.set_page_config(page_title="Stores Browser", layout="wide")


# ─────────────────────────────────────────────────────────────────────────────
# Data access
# ─────────────────────────────────────────────────────────────────────────────
def fetch_all(store, domain):
    """Fetch all rows from a store, optionally filtered by domain."""
    obj_type = store._objectType
    session = store._dbsession._session
    stmt = select(obj_type) if domain is None else select(obj_type).filter_by(domain=domain)
    rows = session.execute(stmt).scalars().all()

    columns = [c.name for c in obj_type.__table__.columns]
    data = [{col: getattr(r, col, None) for col in columns} for r in rows]
    return columns, data


# ─────────────────────────────────────────────────────────────────────────────
# Store descriptors (icon, colours, explanations)
# ─────────────────────────────────────────────────────────────────────────────
STORE_META = {
    "DataStore": {
        "icon": "🗄️",
        "title": "Data Artifacts",
        "accent": "#00d2d3",
        "summary": (
            "Versioned datasets used as model inputs and labels. Each artifact is "
            "content-addressed (by hash) and split into immutable <b>atoms</b> "
            "(e.g. parquet tables) that can be referenced directly from SQL queries."
        ),
        "columns_help": {
            "name": "Logical artifact name.",
            "domain": "Namespace grouping related artifacts.",
            "hash": "Content hash — uniquely identifies this version.",
            "parent": "Hash of the previous version (lineage).",
            "uri": "Physical location (file:// or s3://).",
            "registration_date": "When this version was registered.",
        },
    },
    "OCIStore": {
        "icon": "📦",
        "title": "Container Images",
        "accent": "#ff6b6b",
        "summary": (
            "OCI/Docker images that package the runtime environment for models and "
            "campaigns. Images are stored compressed (zstd) and can be reproduced "
            "from <b>buildfiles</b> — multiple buildfile hashes may map to one image."
        ),
        "columns_help": {
            "name": "Image repository name.",
            "domain": "Namespace grouping related images.",
            "hash": "Image digest (sha256, without prefix).",
            "uri": "Physical location (file:// or s3://).",
            "registration_date": "When this image was registered.",
        },
    },
    "ModelStore": {
        "icon": "🤖",
        "title": "Models",
        "accent": "#c9b3ff",
        "summary": (
            "Trained machine-learning models. Each model is content-addressed and "
            "linked to its predecessor, giving you a full version lineage. Models "
            "are packaged as archives and loaded on demand."
        ),
        "columns_help": {
            "name": "Logical model name.",
            "domain": "Namespace grouping related models.",
            "hash": "Content hash — uniquely identifies this version.",
            "parent": "Hash of the previous version (lineage).",
            "uri": "Physical location (file:// or s3://).",
            "registration_date": "When this version was registered.",
        },
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────────────────────────────────────
def inject_css() -> None:
    """Inject the custom CSS of the Stores page."""
    st.markdown(
        """
        <style>
        .stores-header { margin-bottom: 0.2rem; }
        .stores-title {
            font-size: 1.9rem; font-weight: 700; margin: 0; line-height: 1.3;
        }
        .stores-sub {
            font-size: 0.95rem; color: #999; margin: 0.2rem 0 1rem 0;
        }
        .store-card {
            border: 1px solid rgba(255,255,255,0.08);
            border-left: 4px solid var(--accent);
            border-radius: 8px;
            background: rgba(255,255,255,0.03);
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.6rem;
        }
        .store-card .sc-title {
            font-size: 1.2rem; font-weight: 700; color: #fff;
            display: flex; align-items: center; gap: 0.5rem;
        }
        .store-card .sc-badge {
            font-size: 0.8rem; font-weight: 600;
            border-radius: 6px; padding: 0.1rem 0.5rem; margin-left: 0.4rem;
        }
        .store-card .sc-desc {
            font-size: 0.88rem; color: #bbb; margin-top: 0.35rem; line-height: 1.5;
        }
        .empty-note {
            font-size: 0.85rem; color: #888; font-style: italic;
            padding: 0.6rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def store_card(meta: dict, n_rows: int) -> None:
    """Render a summary card for a store.

    Args:
        meta (dict): Store descriptor from ``STORE_META``.
        n_rows (int): Number of entries shown.
    """
    label = "entry" if n_rows == 1 else "entries"
    accent = meta["accent"]
    st.markdown(
        f"""
        <div class="store-card" style="--accent:{accent};">
            <div class="sc-title">{meta["icon"]} {meta["title"]}
                <span class="sc-badge"
                      style="color:{accent};background:{accent}22;
                             border:1px solid {accent}55;">
                    {n_rows} {label}
                </span>
            </div>
            <div class="sc-desc">{meta["summary"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────────────────────
def render_store(name: str, store, domain: str | None, search: str) -> int:
    """Render a store's entries as a filtered table with a column reference.

    Args:
        name (str): Store key in ``STORE_META``.
        store: Store instance to query.
        domain (str | None): Domain filter, or None for all domains.
        search (str): Case-insensitive text matched against all columns.

    Returns:
        int: Number of displayed entries.
    """
    meta = STORE_META[name]
    cols, data = fetch_all(store, domain)
    df = pd.DataFrame(data, columns=cols)

    # Text search across all columns
    if search and not df.empty:
        mask = df.apply(
            lambda row: row.astype(str).str.contains(search, case=False, na=False).any(),
            axis=1,
        )
        df = df[mask]

    store_card(meta, len(df))

    if df.empty:
        st.markdown(
            '<div class="empty-note">No entries found for the current filters.</div>',
            unsafe_allow_html=True,
        )
        return 0

    # Per-column help + friendly formatting
    col_config = {}
    for c in df.columns:
        help_txt = meta["columns_help"].get(c)
        if c == "uri":
            col_config[c] = st.column_config.TextColumn(c, help=help_txt, width="large")
        elif c in ("hash", "parent"):
            col_config[c] = st.column_config.TextColumn(c, help=help_txt, width="medium")
        elif "date" in c:
            col_config[c] = st.column_config.DatetimeColumn(
                c, help=help_txt, format="YYYY-MM-DD HH:mm"
            )
        else:
            col_config[c] = st.column_config.Column(c, help=help_txt)

    # Newest first when a registration date exists
    if "registration_date" in df.columns:
        df = df.sort_values("registration_date", ascending=False, na_position="last")

    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config=col_config,
    )

    with st.expander("Column reference"):
        for c in df.columns:
            desc = meta["columns_help"].get(c, "—")
            st.markdown(f"- **`{c}`** — {desc}")

    return len(df)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    """Render the Stores page."""
    inject_css()

    st.markdown(
        """
        <div class="stores-header">
            <p class="stores-title">🏬 Stores Browser</p>
            <p class="stores-sub">
                Inspect the artifacts, container images and models tracked by the
                platform. Everything is content-addressed and versioned.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Persisted (applied) filter state
    st.session_state.setdefault("stores_domain", None)
    st.session_state.setdefault("stores_search", "")

    # --- Sidebar filter form (only queries on Apply) ---
    with st.sidebar:
        st.header("Filters")
        with st.form("stores_filters"):
            domain_input = st.text_input(
                "Domain",
                value=st.session_state["stores_domain"] or "",
                help="Leave empty to show all domains.",
            )
            search_input = st.text_input(
                "Search",
                value=st.session_state["stores_search"],
                help="Match any column value.",
            )
            col_apply, col_reset = st.columns(2)
            applied = col_apply.form_submit_button("Apply", type="primary", width="stretch")
            reset = col_reset.form_submit_button("Reset", width="stretch")

        if applied:
            st.session_state["stores_domain"] = domain_input.strip() or None
            st.session_state["stores_search"] = search_input.strip()
        if reset:
            st.session_state["stores_domain"] = None
            st.session_state["stores_search"] = ""

        active_domain = st.session_state["stores_domain"]
        active_search = st.session_state["stores_search"]
        active = []
        if active_domain:
            active.append(f"domain = `{active_domain}`")
        if active_search:
            active.append(f"search = `{active_search}`")
        st.caption("Active filters: " + (", ".join(active) if active else "none"))

    domain = st.session_state["stores_domain"]
    search = st.session_state["stores_search"]

    stores = [
        ("DataStore", DataStore()),
        ("OCIStore", OCIStore()),
        ("ModelStore", ModelStore()),
    ]

    # --- Summary metrics (domain-filtered counts) ---
    counts = {title: len(fetch_all(store, domain)[1]) for title, store in stores}

    m1, m2, m3 = st.columns(3)
    m1.metric("🗄️ Data Artifacts", counts["DataStore"])
    m2.metric("📦 Container Images", counts["OCIStore"])
    m3.metric("🤖 Models", counts["ModelStore"])

    st.divider()

    # --- Tabs per store ---
    tabs = st.tabs([f"{STORE_META[t]['icon']} {STORE_META[t]['title']}" for t, _ in stores])
    for (title, store), tab in zip(stores, tabs):
        with tab:
            render_store(title, store, domain, search)


if __name__ == "__main__":
    main()
