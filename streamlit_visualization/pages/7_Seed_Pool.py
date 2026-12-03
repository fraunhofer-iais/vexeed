"""Seed Pool visualization dashboard for Streamlit.

This module provides a comprehensive visual analysis of the genetic algorithm's
seed pool evolution across iterations. It loads artifacts from MLflow, computes
derived metrics (slot age, turnover, fitness correlations, etc.), and renders
interactive Altair charts within a multi-tab Streamlit layout.
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import yaml

os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from streamlit_visualization.shared_state import get_global_store

alt.data_transformers.disable_max_rows()

# ── UI color palette constants ────────────────────────────────────────────── #
COLOR_CHANGE = "#ff2d55"
COLOR_POSITIVE = "#ff6b6b"
COLOR_NEGATIVE = "#00d2d3"
COLOR_WARN = "#ffd700"
COLOR_MUTED = "#888"
COLOR_BORDER = "#555"
COLOR_ACCENT = "#7c4dff"
COLOR_SUCCESS = "#00e676"

# CSV basenames expected inside the `seedpool/` artifact directory.
_SEEDPOOL_FILES = [
    "seeds_registry",
    "pool_snapshots",
    "iteration_events",
    "mutation_counts",
    "fitness_vals",
    "fitness_probs",
]


# ═══════════════════════════════════════════════════════════════════════════ #
#  Artifact loading
# ═══════════════════════════════════════════════════════════════════════════ #
@st.cache_data(show_spinner=False)
def is_analytics_enabled(run_id: str) -> bool:
    """Return whether analytics are enabled in the run configuration."""
    client = MlflowClient()

    try:
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = client.download_artifacts(
                run_id,
                "configuration",
                dst_path=tmp,
            )

            for filename in ("config.yml", "config.yaml"):
                config_path = os.path.join(config_dir, filename)
                if not os.path.isfile(config_path):
                    continue

                with open(config_path, encoding="utf-8") as file:
                    config = yaml.safe_load(file) or {}

                return config.get("analytics") is True

    except (MlflowException, OSError, yaml.YAMLError):
        pass

    return False


@st.cache_data(show_spinner="Loading seed pool artifacts …")
def load_seedpool_artifacts(run_id: str) -> dict[str, pd.DataFrame] | None:
    """Downloads and parses seed-pool CSV artifacts from an MLflow run.

    Checks for the presence of a ``seedpool/`` directory in the run's artifact
    store, downloads all expected CSV files, and optionally loads the companion
    ``defectcorpus/defectcorpus.csv`` if available.

    Args:
        run_id: The MLflow run ID whose artifacts should be loaded.

    Returns:
        A dictionary mapping artifact basenames (e.g. ``"pool_snapshots"``,
        ``"seeds_registry"``) to their parsed DataFrames. Returns ``None`` if
        the run has no ``seedpool/`` directory or if a fatal error occurs.
    """
    client = MlflowClient()
    try:
        items = client.list_artifacts(run_id)
        has_seedpool = any(it.path == "seedpool" or it.path.startswith("seedpool/") for it in items)
        if not has_seedpool:
            return None

        # Suppress noisy MLflow download logs.
        mlflow_logger = logging.getLogger("mlflow")
        orig_level = mlflow_logger.level
        mlflow_logger.setLevel(logging.ERROR)
        out: dict[str, pd.DataFrame] = {}

        with tempfile.TemporaryDirectory() as tmp:
            # Redirect stdout/stderr to swallow progress bars.
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                sp_path = client.download_artifacts(run_id, "seedpool", dst_path=tmp)

            for name in _SEEDPOOL_FILES:
                fp = os.path.join(sp_path, f"{name}.csv")
                if os.path.exists(fp) and os.path.getsize(fp) > 0:
                    out[name] = pd.read_csv(fp, sep=";")

            # Attempt to load the optional defectcorpus artifact.
            has_tc = any(
                it.path == "defectcorpus" or it.path.startswith("defectcorpus/") for it in items
            )
            if has_tc:
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    tc_path = client.download_artifacts(run_id, "defectcorpus", dst_path=tmp)
                tc_csv = os.path.join(tc_path, "defectcorpus.csv")
                if os.path.exists(tc_csv) and os.path.getsize(tc_csv) > 0:
                    out["defectcorpus"] = pd.read_csv(tc_csv, sep=";")

        mlflow_logger.setLevel(orig_level)

        # Ensure display ID columns are string-typed for consistent lookups.
        reg = out.get("seeds_registry")
        if reg is not None:
            for col in ("display_id", "parent_display_id"):
                if col in reg.columns:
                    reg[col] = reg[col].astype("string")
            out["seeds_registry"] = reg
        return out
    except MlflowException:
        return None
    except Exception as exc:
        st.error(f"Failed to load seed-pool artifacts: {exc}")
        return None


# ═══════════════════════════════════════════════════════════════════════════ #
#  Parsing helpers
# ═══════════════════════════════════════════════════════════════════════════ #
def _parse_ids(val: object) -> list[str]:
    """Parses a comma-separated string of seed display IDs.

    Handles ``None``, ``NaN``, and empty strings gracefully.

    Args:
        val: Raw cell value from a DataFrame (may be str, float, or None).

    Returns:
        A list of trimmed, non-empty display ID strings.
    """
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    return [p.strip() for p in s.split(",") if p.strip()]


def _primary_seed(val: object) -> str | None:
    """Extracts the first (primary) seed ID from a comma-separated list.

    Args:
        val: Raw cell value containing comma-separated display IDs.

    Returns:
        The first display ID string, or ``None`` if the value is empty.
    """
    ids = _parse_ids(val)
    return ids[0] if ids else None


@st.cache_data(show_spinner=False)
def compute_slot_age(snapshots_df: pd.DataFrame) -> pd.DataFrame:
    """Computes per-slot age (consecutive iterations with the same primary seed).

    For each slot, the age counter starts at 0 when a new primary seed appears
    and increments by 1 for each subsequent iteration that retains the same seed.

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame with columns
            ``iteration``, ``slot``, and ``seed_ids``.

    Returns:
        A copy of the input with an added ``age`` column and a helper
        ``primary_display_id`` column.
    """
    df = snapshots_df.copy()
    df["primary_display_id"] = df["seed_ids"].apply(_primary_seed)
    df = df.sort_values(["slot", "iteration"]).reset_index(drop=True)

    # Sentinel keeps None == None, as in the original loop.
    key = df["primary_display_id"].fillna("__none__")
    new_run = (df["slot"] != df["slot"].shift()) | (key != key.shift())

    # Each run of identical seeds within a slot gets an id; age = position in run.
    run_id = new_run.cumsum()
    df["age"] = df.groupby(run_id).cumcount()
    return df


def _wide_to_long(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """Converts a wide-format DataFrame with ``slot_N`` columns to long format.

    Expects the DataFrame to have an ``iteration`` column and one or more
    columns named ``slot_0``, ``slot_1``, etc.

    Args:
        df: Wide-format DataFrame (one row per iteration, one column per slot).
        value_name: Name for the melted value column in the output.

    Returns:
        Long-format DataFrame with columns ``iteration``, ``slot`` (int),
        and ``value_name``.
    """
    long = df.melt(id_vars="iteration", var_name="slot_label", value_name=value_name)
    long["slot"] = long["slot_label"].str.replace("slot_", "", regex=False).astype(int)
    return long[["iteration", "slot", value_name]]


# ═══════════════════════════════════════════════════════════════════════════ #
#  Label-change detection
# ═══════════════════════════════════════════════════════════════════════════ #
@st.cache_data(show_spinner=False)
def compute_label_change_positions(
    defectcorpus_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Identifies (iteration, slot, position) triples where a label change occurred.

    Cross-references the test corpus (which records oracle responses) with
    iteration events (which map batch indices to slots) to determine where
    in the pool grid a defect was exposed.

    Args:
        defectcorpus_df: The ``defectcorpus.csv`` DataFrame, or ``None``.
        events_df: The ``iteration_events.csv`` DataFrame, or ``None``.

    Returns:
        DataFrame with columns ``iteration``, ``slot``, ``position``. Empty
        DataFrame if inputs are missing or no changes are found.
    """
    if defectcorpus_df is None or defectcorpus_df.empty:
        return pd.DataFrame(columns=["iteration", "slot", "position"])
    if events_df is None or events_df.empty:
        return pd.DataFrame(columns=["iteration", "slot", "position"])

    # Build a mapping: iteration → ordered list of slots that were selected.
    sel = events_df[events_df["event"] == "select"].copy()
    sel["slot"] = sel["slot"].astype(int)
    iter_slot_list: dict[int, list[int]] = {}
    for _, row in sel.iterrows():
        it, slot = int(row["iteration"]), int(row["slot"])
        if it not in iter_slot_list:
            iter_slot_list[it] = []
        if slot not in iter_slot_list[it]:
            iter_slot_list[it].append(slot)

    # Map each defectcorpus row (Iteration, Batch_Index) to a (slot, position).
    results = []
    for _, tc in defectcorpus_df.iterrows():
        it = int(tc["Iteration"])
        bi = int(tc["Batch_Index"])
        slots = iter_slot_list.get(it, [])
        if bi >= len(slots):
            continue
        slot = slots[bi]
        results.append({"iteration": it, "slot": slot, "position": 0})

    return (
        pd.DataFrame(results)
        if results
        else pd.DataFrame(columns=["iteration", "slot", "position"])
    )


# ═══════════════════════════════════════════════════════════════════════════ #
#  Analysis helpers
# ═══════════════════════════════════════════════════════════════════════════ #
@st.cache_data(show_spinner=False)
def compute_slot_turnover(snapshots_df: pd.DataFrame) -> pd.DataFrame:
    """Computes replacement statistics for each pool slot.

    A "replacement" is defined as a change in the primary seed ID between
    two consecutive iterations for the same slot.

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame.

    Returns:
        DataFrame with one row per slot and columns: ``slot``,
        ``total_replacements``, ``mean_tenure``, ``max_tenure``,
        ``min_tenure``, ``n_distinct_seeds``.
    """
    df = snapshots_df.copy()
    df["primary_display_id"] = df["seed_ids"].apply(_primary_seed)
    df = df.sort_values(["slot", "iteration"]).reset_index(drop=True)
    rows = []
    for slot, grp in df.groupby("slot"):
        pids = grp["primary_display_id"].tolist()
        n_rep = 0
        tenures: list[int] = []
        cur = 1
        for i in range(1, len(pids)):
            if pids[i] != pids[i - 1]:
                n_rep += 1
                tenures.append(cur)
                cur = 1
            else:
                cur += 1
        tenures.append(cur)
        rows.append(
            {
                "slot": int(slot),
                "total_replacements": n_rep,
                "mean_tenure": float(np.mean(tenures)),
                "max_tenure": max(tenures),
                "min_tenure": min(tenures),
                "n_distinct_seeds": len(set(p for p in pids if p is not None)),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def compute_survival_curves(snapshots_df: pd.DataFrame) -> pd.DataFrame:
    """Computes the lifetime of each seed across all pool snapshots.

    Lifetime is measured as ``last_seen - first_seen + 1`` in iteration units.

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame.

    Returns:
        DataFrame with columns: ``display_id``, ``first_seen``, ``last_seen``,
        ``lifetime``, ``slot``.
    """
    df = snapshots_df.copy().sort_values(["slot", "iteration"])
    lifetimes: dict[str, dict] = {}
    for _, r in df.iterrows():
        it, slot = int(r["iteration"]), int(r["slot"])
        for did in _parse_ids(r["seed_ids"]):
            if did not in lifetimes:
                lifetimes[did] = {"first_seen": it, "last_seen": it, "slot": slot}
            else:
                lifetimes[did]["last_seen"] = it
    rows = [
        {
            "display_id": did,
            "first_seen": v["first_seen"],
            "last_seen": v["last_seen"],
            "lifetime": v["last_seen"] - v["first_seen"] + 1,
            "slot": v["slot"],
        }
        for did, v in lifetimes.items()
    ]
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def compute_origin_dominance(
    snapshots_df: pd.DataFrame, seeds_df: pd.DataFrame | None
) -> pd.DataFrame:
    """Computes per-iteration dominance of each origin in the pool.

    For each iteration, determines which origin is most represented in each
    slot (by majority vote of the seed IDs in that slot), then counts how
    many slots each origin dominates.

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame.
        seeds_df: The ``seeds_registry`` DataFrame (must contain
            ``display_id`` and ``origin_number``), or ``None``.

    Returns:
        DataFrame with columns: ``iteration``, ``origin_number``, ``count``,
        ``fraction``.
    """
    if seeds_df is None or seeds_df.empty:
        return pd.DataFrame(columns=["iteration", "origin_number", "count", "fraction"])

    # Build display_id → origin_number lookup.
    lut: dict[str, int] = {}
    for _, sr in seeds_df.iterrows():
        did = str(sr.get("display_id", ""))
        o = sr.get("origin_number")
        if did and did.lower() != "nan" and pd.notna(o):
            lut[did] = int(o)

    rows = []
    for it, grp in snapshots_df.groupby("iteration"):
        c: Counter = Counter()
        total = 0
        for _, r in grp.iterrows():
            ids = _parse_ids(r["seed_ids"])
            if not ids:
                continue
            total += 1
            origins = [lut[d] for d in ids if d in lut]
            if origins:
                c[Counter(origins).most_common(1)[0][0]] += 1
        for o, cnt in c.items():
            rows.append(
                {
                    "iteration": int(it),
                    "origin_number": o,
                    "count": cnt,
                    "fraction": cnt / total if total else 0,
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def compute_origin_pool_counts(
    snapshots_df: pd.DataFrame, seeds_df: pd.DataFrame | None
) -> pd.DataFrame:
    """Counts the number of seeds per origin per iteration in the pool.

    Unlike :func:`compute_origin_dominance`, this counts individual seed
    occurrences rather than slot-level majority votes.

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame.
        seeds_df: The ``seeds_registry`` DataFrame, or ``None``.

    Returns:
        DataFrame with columns: ``iteration``, ``origin_number``,
        ``seed_count``. Empty DataFrame if origin data is unavailable.
    """
    if seeds_df is None or seeds_df.empty:
        return pd.DataFrame()
    reg = seeds_df[["display_id", "origin_number"]].copy()
    reg["display_id"] = reg["display_id"].astype(str)
    reg = reg.dropna(subset=["origin_number"])
    try:
        reg["origin_number"] = reg["origin_number"].astype(int)
    except Exception:
        return pd.DataFrame()
    lut = dict(zip(reg["display_id"], reg["origin_number"]))

    rows = []
    for _, r in snapshots_df.iterrows():
        it = int(r["iteration"])
        for did in _parse_ids(r["seed_ids"]):
            if did in lut:
                rows.append({"iteration": it, "origin_number": lut[did]})
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .groupby(["iteration", "origin_number"])
        .size()
        .reset_index(name="seed_count")
    )


@st.cache_data(show_spinner=False)
def compute_fitness_selection_correlation(events_df, fitness_vals_df) -> pd.DataFrame:
    """Joins selection events with their corresponding fitness values.

    Args:
        events_df: The ``iteration_events`` DataFrame, or ``None``.
        fitness_vals_df: The ``fitness_vals`` DataFrame, or ``None``.

    Returns:
        DataFrame with columns: ``iteration``, ``slot``,
        ``fitness_at_selection``.
    """
    if events_df is None or fitness_vals_df is None:
        return pd.DataFrame(columns=["iteration", "slot", "fitness_at_selection"])
    sel = events_df[events_df["event"] == "select"].copy()
    fv = _wide_to_long(fitness_vals_df, "fitness_val")
    m = sel.merge(fv, on=["iteration", "slot"], how="left")
    return m[["iteration", "slot", "fitness_val"]].rename(
        columns={"fitness_val": "fitness_at_selection"}
    )


@st.cache_data(show_spinner=False)
def compute_gini_series(fitness_probs_df: pd.DataFrame) -> pd.DataFrame:
    """Computes the Gini coefficient of selection probabilities per iteration.

    The Gini coefficient measures inequality in the probability distribution:
    0 = perfectly uniform, 1 = all mass on a single slot.

    Args:
        fitness_probs_df: Wide-format DataFrame with ``iteration`` and
            ``slot_N`` columns containing selection probabilities.

    Returns:
        DataFrame with columns: ``iteration``, ``gini``.
    """
    slot_cols = [c for c in fitness_probs_df.columns if c.startswith("slot_")]
    rows = []
    for _, r in fitness_probs_df.iterrows():
        it = int(r["iteration"])
        vals = r[slot_cols].astype(float).values
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if len(vals) < 2:
            rows.append({"iteration": it, "gini": np.nan})
            continue
        v = np.sort(vals)
        n = len(v)
        gini = (2 * np.dot(np.arange(1, n + 1), v) - (n + 1) * v.sum()) / (n * v.sum())
        rows.append({"iteration": it, "gini": float(np.clip(gini, 0, 1))})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def compute_first_selection_after_origin_turnover(
    snapshots_df: pd.DataFrame,
    seeds_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Finds the first iteration each slot is selected AFTER a complete origin turnover.

    This is the iteration where the fitness value first reflects the NEW seeds'
    actual coverage contribution (rather than a backup/mean value).

    A complete origin turnover occurs when the set of origins in a slot at
    iteration *t* is entirely disjoint from the set at iteration *t+1*.

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame.
        seeds_df: The ``seeds_registry`` DataFrame, or ``None``.
        events_df: The ``iteration_events`` DataFrame, or ``None``.

    Returns:
        DataFrame with columns: ``slot``, ``turnover_iteration`` (last iter
        with old seeds), ``replacement_iteration`` (iter when new seeds arrive),
        ``first_real_fitness_iteration`` (first selection after turnover — when
        coverage is actually measured for the new seeds).
    """
    if seeds_df is None or seeds_df.empty or events_df is None or events_df.empty:
        return pd.DataFrame(
            columns=[
                "slot",
                "turnover_iteration",
                "replacement_iteration",
                "first_real_fitness_iteration",
            ]
        )

    # Build display_id → origin_number lookup.
    origin_lookup: dict[str, int] = {}
    for _, sr in seeds_df.iterrows():
        did = str(sr.get("display_id", ""))
        o = sr.get("origin_number")
        if did and did.lower() != "nan" and pd.notna(o):
            origin_lookup[did] = int(o)

    if not origin_lookup:
        return pd.DataFrame(
            columns=[
                "slot",
                "turnover_iteration",
                "replacement_iteration",
                "first_real_fitness_iteration",
            ]
        )

    # Detect complete origin turnovers (same logic as before).
    turnovers: list[dict] = []
    for slot, grp in snapshots_df.groupby("slot"):
        grp = grp.sort_values("iteration").reset_index(drop=True)
        prev_origins: set[int] = set()
        prev_iter: int | None = None

        for _, r in grp.iterrows():
            it = int(r["iteration"])
            ids = _parse_ids(r["seed_ids"])
            curr_origins = {origin_lookup[d] for d in ids if d in origin_lookup}

            if (
                prev_iter is not None
                and prev_origins
                and curr_origins
                and prev_origins.isdisjoint(curr_origins)
            ):
                turnovers.append(
                    {
                        "slot": int(slot),
                        "turnover_iteration": prev_iter,
                        "replacement_iteration": it,
                    }
                )

            prev_origins = curr_origins
            prev_iter = it

    if not turnovers:
        return pd.DataFrame(
            columns=[
                "slot",
                "turnover_iteration",
                "replacement_iteration",
                "first_real_fitness_iteration",
            ]
        )

    # Build selection lookup: for each slot, sorted list of iterations where it was selected.
    sel = events_df[events_df["event"] == "select"][["iteration", "slot"]].copy()
    sel["slot"] = sel["slot"].astype(int)
    sel["iteration"] = sel["iteration"].astype(int)
    slot_selections: dict[int, np.ndarray] = {}
    for s, g in sel.groupby("slot"):
        slot_selections[int(s)] = np.sort(g["iteration"].values)

    # For each turnover, find the first selection at or after the replacement iteration.
    rows = []
    for t in turnovers:
        slot = t["slot"]
        replacement_iter = t["replacement_iteration"]
        selections = slot_selections.get(slot, np.array([]))

        # Binary search for first selection >= replacement_iteration
        idx = np.searchsorted(selections, replacement_iter, side="left")
        first_sel = int(selections[idx]) if idx < len(selections) else None

        rows.append(
            {
                "slot": slot,
                "turnover_iteration": t["turnover_iteration"],
                "replacement_iteration": replacement_iter,
                "first_real_fitness_iteration": first_sel,
            }
        )

    return pd.DataFrame(rows)


def _gini(values: np.ndarray) -> float:
    """Computes the Gini coefficient for a 1-D array of non-negative values.

    Args:
        values: Array-like of non-negative numeric values.

    Returns:
        Gini coefficient in [0, 1]. Returns 0.0 for empty or all-zero inputs.
    """
    v = np.array(values, dtype=float)
    if len(v) == 0 or v.sum() == 0:
        return 0.0
    v = np.sort(v)
    n = len(v)
    return float((2 * np.sum(np.arange(1, n + 1) * v) / (n * v.sum())) - (n + 1) / n)


# ═══════════════════════════════════════════════════════════════════════════ #
#  Tab 1 — Pool State Timeline
# ═══════════════════════════════════════════════════════════════════════════ #
def render_timeline(
    snapshots_df: pd.DataFrame,
    events_df: pd.DataFrame | None,
    seeds_df: pd.DataFrame | None,
    extras: dict[str, pd.DataFrame],
    change_df: pd.DataFrame,
) -> None:
    """Renders the Pool State Timeline tab.

    Displays a heatmap grid where columns are iterations and rows are pool
    slots (or individual seed positions within slots). Supports multiple
    colour encodings and optional label-change overlay markers.

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame.
        events_df: The ``iteration_events`` DataFrame, or ``None``.
        seeds_df: The ``seeds_registry`` DataFrame, or ``None``.
        extras: Dictionary of additional DataFrames (fitness values, probs, etc.).
        change_df: Label-change positions as returned by
            :func:`compute_label_change_positions`.
    """
    st.markdown("### Pool State Timeline")
    st.caption(
        "**What it shows:** The full evolution of every pool slot across all iterations. "
        "Each **column** is one iteration; each **row** is a pool slot (or an individual seed "
        "position within a slot in seed mode). "
        "Cell colour encodes the property chosen below (origin, mutation depth, activity, etc.). "
        "**◆ diamonds** mark iterations/slots where an oracle label change (defect) was detected. "
        "Use *batch mode* to aggregate a whole slot into one cell; use *seed mode* to see "
        "each position within a batch individually."
    )

    all_iterations = sorted(snapshots_df["iteration"].unique().tolist())
    all_slots = sorted(snapshots_df["slot"].unique().tolist())
    parsed_all = snapshots_df["seed_ids"].apply(_parse_ids)
    batch_size = max((len(x) for x in parsed_all), default=1)
    batch_size = max(1, int(batch_size))

    # Auto-enable batch mode when the total number of seed-level cells is large.
    total_cells = len(all_iterations) * len(all_slots) * batch_size
    default_batch_mode = total_cells > 5000

    batch_mode = st.checkbox(
        "Batch mode (one cell per slot)",
        value=default_batch_mode,
        help=(
            f"Total seed-level cells: {total_cells:,}. "
            "When enabled, each cell represents an entire batch (slot). "
            "Automatically enabled when cell count exceeds 5,000."
        ),
    )

    # Build the list of available colour-encoding options based on mode and data.
    if batch_mode:
        color_options = [
            "origin_number",
            "mutation_count",
            "created_iteration",
            "slot_age",
            "activity",
            "label_change",
        ]
    else:
        color_options = [
            "origin_number",
            "display_id",
            "mutation_count",
            "label",
            "created_iteration",
            "slot_age",
            "activity",
            "label_change",
        ]
    if "fitness_vals" in extras:
        color_options.append("fitness_val")
        color_options.append("fitness_norm")
    if "fitness_probs" in extras:
        color_options.append("fitness_prob")

    col_mode, col_range = st.columns([0.35, 0.65])
    with col_mode:
        color_by = st.selectbox(
            "Color cells by",
            color_options,
            help=(
                "• **origin_number** — dominant original resource in the batch\n"
                + (
                    "• **display_id** — rapid colour changes signal slot turnover\n"
                    if not batch_mode
                    else ""
                )
                + "• **mutation_count** — average lineage depth\n"
                "• **slot_age** — iterations since this slot last changed\n"
                "• **activity** — per-iteration select / replace / idle\n"
                "• **label_change** — whether a change occurred in this batch\n"
                "• **fitness_val / fitness_prob** — from fitness logs"
            ),
        )

    # Dynamic description of the currently selected color mode.
    _color_descriptions = {
        "origin_number": "Each color is indicating a different primal seed/slot",
        "display_id": (
            "Unique seed identifier. Rapid colour changes between iterations "
            "indicate high slot turnover."
        ),
        "mutation_count": (
            "Average number of mutations applied in the lineage. "
            "Brighter = more heavily mutated descendants."
        ),
        "label": (
            "The oracle label assigned to the seed. Useful for spotting label "
            "distribution across the pool."
        ),
        "created_iteration": (
            "Iteration at which the seed was first created. Shows how old the pool content is."
        ),
        "slot_age": (
            "Number of consecutive iterations this slot has held the same seed. "
            "High age = stable elite."
        ),
        "activity": (
            "Whether the slot was selected as parent, replaced, both, or idle in each iteration."
        ),
        "label_change": (
            "Highlights cells where the oracle changed its label — a detected defect."
        ),
        "fitness_val": "Raw fitness value assigned to the slot. Brighter = higher fitness.",
        "fitness_norm": (
            "Per-iteration min-max normalized fitness (0 = worst in that iteration, "
            "1 = best). Comparable across iterations."
        ),
        "fitness_prob": (
            "Selection probability derived from fitness. "
            "Brighter = more likely to be chosen as parent."
        ),
    }
    _desc = _color_descriptions.get(color_by, "")
    if _desc:
        st.caption(f"ℹ️ {_desc}")

    with col_range:
        if len(all_iterations) > 1:
            it_min, it_max = st.slider(
                "Iteration range",
                min_value=min(all_iterations),
                max_value=max(all_iterations),
                value=(min(all_iterations), max(all_iterations)),
            )
        else:
            it_min = it_max = all_iterations[0]

    show_change_overlay = st.checkbox(
        "Show label-change overlay (◆)",
        value=True,
        help="Overlay diamond markers on cells where a label change was detected.",
    )

    window_iters = [i for i in all_iterations if it_min <= i <= it_max]
    if not window_iters:
        st.info("No iterations in the selected range.")
        return

    # Pre-compute label-change lookup sets for fast membership testing.
    change_position_set: set[tuple[int, int, int]] = set()
    change_slot_set: set[tuple[int, int]] = set()
    if not change_df.empty:
        for _, fr in change_df.iterrows():
            change_position_set.add((int(fr["iteration"]), int(fr["slot"]), int(fr["position"])))
            change_slot_set.add((int(fr["iteration"]), int(fr["slot"])))

    # Delegate rendering to the appropriate mode-specific function.
    if batch_mode:
        _render_batch_mode(
            snapshots_df=snapshots_df,
            seeds_df=seeds_df,
            events_df=events_df,
            extras=extras,
            change_slot_set=change_slot_set,
            all_slots=all_slots,
            window_iters=window_iters,
            batch_size=batch_size,
            color_by=color_by,
            show_change_overlay=show_change_overlay,
            it_min=it_min,
            it_max=it_max,
        )
    else:
        _render_seed_mode(
            snapshots_df=snapshots_df,
            seeds_df=seeds_df,
            events_df=events_df,
            extras=extras,
            change_position_set=change_position_set,
            all_slots=all_slots,
            window_iters=window_iters,
            batch_size=batch_size,
            color_by=color_by,
            show_change_overlay=show_change_overlay,
            it_min=it_min,
            it_max=it_max,
        )

    # Footer statistics.
    n_it = len(window_iters)
    n_change_events = len(change_df)
    mode_label = "batch" if batch_mode else "seed"
    visible_cells = n_it * len(all_slots) if batch_mode else n_it * len(all_slots) * batch_size
    st.caption(
        f"**{mode_label} mode** · {visible_cells:,} visible cells · "
        f"{n_it} iterations × {len(all_slots)} slots"
        + (f" × {batch_size} positions" if not batch_mode else "")
        + f" · **{n_change_events}** label change(s) detected"
    )

    if not change_df.empty:
        with st.expander(f"Label change details ({n_change_events} total changes)"):
            st.dataframe(
                change_df.sort_values(["iteration", "slot"]).reset_index(drop=True),
                width='stretch',
            )


def _render_batch_mode(
    snapshots_df: pd.DataFrame,
    seeds_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
    extras: dict[str, pd.DataFrame],
    change_slot_set: set[tuple[int, int]],
    all_slots: list[int],
    window_iters: list[int],
    batch_size: int,
    color_by: str,
    show_change_overlay: bool,
    it_min: int,
    it_max: int,
) -> None:
    """Renders the timeline heatmap in batch mode (one cell per slot per iteration).

    Aggregates seed-level properties to a single value per slot (e.g., majority
    vote for origin, mean for numeric properties).

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame.
        seeds_df: The ``seeds_registry`` DataFrame, or ``None``.
        events_df: The ``iteration_events`` DataFrame, or ``None``.
        extras: Additional fitness/probability DataFrames.
        change_slot_set: Set of ``(iteration, slot)`` tuples with label changes.
        all_slots: Sorted list of all slot indices.
        window_iters: Filtered list of iterations within the user-selected range.
        batch_size: Maximum number of seeds per slot (for display sizing).
        color_by: The property to use for cell colouring.
        show_change_overlay: Whether to render diamond markers on change cells.
        it_min: Lower bound of the iteration range filter.
        it_max: Upper bound of the iteration range filter.
    """
    # Build fast lookup: (iteration, slot) → list of display IDs.
    snap_lookup: dict[tuple[int, int], list[str]] = {
        (int(r["iteration"]), int(r["slot"])): _parse_ids(r["seed_ids"])
        for _, r in snapshots_df.iterrows()
    }

    # Build seed property lookup from registry.
    seed_props: dict[str, dict] = {}
    if seeds_df is not None and not seeds_df.empty:
        for _, sr in seeds_df.iterrows():
            did = str(sr.get("display_id", ""))
            if did and did.lower() != "nan":
                seed_props[did] = sr.to_dict()

    # Construct the grid DataFrame (one row per cell).
    rows = []
    for it in window_iters:
        for slot in all_slots:
            ids = snap_lookup.get((it, slot), [])
            rows.append(
                {
                    "iteration": it,
                    "slot": slot,
                    "has_change": (it, slot) in change_slot_set,
                    "is_empty": not ids
                    or all(i is None or (isinstance(i, str) and i.lower() == "nan") for i in ids),
                    "seed_ids": ids,
                }
            )

    grid = pd.DataFrame(rows)
    grid["slot_str"] = grid["slot"].astype(str)
    color_type = "nominal"

    # ── Compute the colour-encoding value for each cell ─────────────────── #
    if color_by == "slot_age":
        ages = compute_slot_age(snapshots_df)[["iteration", "slot", "age"]]
        grid = grid.merge(ages, on=["iteration", "slot"], how="left")
        grid["value"] = grid["age"]
        color_type = "quantitative"
    elif color_by == "activity":
        activity = pd.DataFrame(columns=["iteration", "slot", "activity"])
        if events_df is not None and not events_df.empty:
            ev = events_df[(events_df["iteration"] >= it_min) & (events_df["iteration"] <= it_max)]
            sel = ev.loc[ev["event"] == "select", ["iteration", "slot"]].drop_duplicates()
            rep = ev.loc[ev["event"] == "replace", ["iteration", "slot"]].drop_duplicates()
            merged = sel.merge(rep, on=["iteration", "slot"], how="outer", indicator=True)
            merged["activity"] = (
                merged["_merge"]
                .map({"both": "selected+replaced", "left_only": "selected"})
                .fillna("replaced")
                .astype("string")
            )
            activity = merged[["iteration", "slot", "activity"]]
        grid = grid.merge(activity, on=["iteration", "slot"], how="left")
        grid["value"] = grid["activity"].astype("string").fillna("idle")
        grid = grid.drop(columns=["activity"], errors="ignore")
    elif color_by == "label_change":
        grid["value"] = grid["has_change"].map({True: "change", False: "no change"})
    elif color_by in ("fitness_val", "fitness_prob", "fitness_norm"):
        # Normalize fitness values per-iteration when fitness_norm is selected.
        if color_by == "fitness_norm":
            src = extras["fitness_vals"]
            long = _wide_to_long(src, value_name="value")
            iter_min = long.groupby("iteration")["value"].transform("min")
            iter_max = long.groupby("iteration")["value"].transform("max")
            denom = (iter_max - iter_min).replace(0, 1)
            long["value"] = (long["value"] - iter_min) / denom
        else:
            src = extras["fitness_vals"] if color_by == "fitness_val" else extras["fitness_probs"]
            long = _wide_to_long(src, value_name="value")
        grid = grid.merge(
            long[["iteration", "slot", "value"]], on=["iteration", "slot"], how="left"
        )
        color_type = "quantitative"
    else:
        # Aggregate seed-level properties to a single value per slot.
        agg_values = []
        for _, row in grid.iterrows():
            ids = row["seed_ids"]
            if not ids:
                agg_values.append(None)
                continue
            props = [seed_props.get(did, {}) for did in ids if did in seed_props]
            if not props:
                agg_values.append(None)
                continue
            vals = [p.get(color_by) for p in props if p.get(color_by) is not None]
            if not vals:
                agg_values.append(None)
                continue
            if color_by in ("mutation_count", "created_iteration", "origin_number"):
                if color_by == "origin_number":
                    # Majority vote for categorical origin.
                    # taking most common seed in the batch, defaults to first occurence if equal quantitiy
                    agg_values.append(Counter(vals).most_common(1)[0][0])
                else:
                    # Mean for numeric properties.
                    try:
                        agg_values.append(float(np.mean([float(v) for v in vals])))
                    except Exception:
                        agg_values.append(None)
                color_type = "quantitative"
            else:
                # Mode for other nominal properties.
                agg_values.append(Counter(str(v) for v in vals).most_common(1)[0][0])
        grid["value"] = agg_values

    # Drop the raw list column before charting.
    grid = grid.drop(columns=["seed_ids"])

    # ── Chart sizing ────────────────────────────────────────────────────── #
    n_it, n_sl = len(window_iters), len(all_slots)
    cell_w = max(4, min(28, 1400 // max(1, n_it)))
    cell_h = max(8, min(28, 800 // max(1, n_sl)))
    slot_domain = [str(s) for s in all_slots]

    # ── Axis encodings ──────────────────────────────────────────────────── #
    _x = alt.X(
        "iteration:O",
        title="Iteration",
        axis=alt.Axis(labelAngle=0),
        scale=alt.Scale(domain=window_iters),
    )
    _y = alt.Y("slot_str:N", title="Slot", sort=slot_domain, scale=alt.Scale(domain=slot_domain))

    # ── Colour encoding selection ───────────────────────────────────────── #
    if color_by == "label_change":
        color_enc = alt.Color(
            "value:N",
            scale=alt.Scale(domain=["no change", "change"], range=["#2a2a2a", COLOR_CHANGE]),
            title="label_change",
        )
    elif color_by == "activity":
        color_enc = alt.Color(
            "value:N",
            scale=alt.Scale(
                domain=["idle", "selected", "replaced", "selected+replaced"],
                range=["#2a2a2a", COLOR_NEGATIVE, COLOR_POSITIVE, COLOR_WARN],
            ),
            title="activity",
        )
    elif color_type == "quantitative":
        color_enc = alt.Color("value:Q", scale=alt.Scale(scheme="viridis"), title=color_by)
    else:
        n_distinct = int(grid["value"].nunique(dropna=True))
        color_enc = alt.Color(
            "value:N",
            scale=alt.Scale(scheme="category20"),
            title=color_by,
            legend=None if n_distinct > 25 else alt.Legend(),
        )

    # ── Build chart layers ──────────────────────────────────────────────── #
    grid["value_str"] = grid["value"].astype(str).fillna("—")
    main_layer = (
        alt.Chart(grid)
        .mark_rect(stroke="#0e1117", strokeWidth=0.4)
        .encode(
            x=_x,
            y=_y,
            color=color_enc,
            tooltip=[
                alt.Tooltip("iteration:O"),
                alt.Tooltip("slot:O"),
                alt.Tooltip("value_str:N", title=color_by),
                alt.Tooltip("has_change:N", title="label_change"),
            ],
        )
    )
    layers = [main_layer]

    # Optional diamond overlay for label-change cells.
    if show_change_overlay:
        change_cells = grid[grid["has_change"]].copy()
        if not change_cells.empty:
            layers.append(
                alt.Chart(change_cells)
                .mark_point(
                    shape="diamond",
                    size=max(40, cell_w * cell_h * 0.25),
                    filled=True,
                    color=COLOR_CHANGE,
                    strokeWidth=1.2,
                    stroke="#fff",
                    opacity=0.92,
                )
                .encode(
                    x=_x,
                    y=_y,
                    tooltip=[alt.Tooltip("iteration:O"), alt.Tooltip("slot:O")],
                )
            )

    st.altair_chart(
        alt.layer(*layers).properties(width=cell_w * n_it, height=cell_h * n_sl),
        width='stretch',
    )


def _render_seed_mode(
    snapshots_df: pd.DataFrame,
    seeds_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
    extras: dict[str, pd.DataFrame],
    change_position_set: set[tuple[int, int, int]],
    all_slots: list[int],
    window_iters: list[int],
    batch_size: int,
    color_by: str,
    show_change_overlay: bool,
    it_min: int,
    it_max: int,
) -> None:
    """Renders the timeline heatmap in seed mode (one cell per seed position).

    Each pool slot is expanded into ``batch_size`` rows, with thin separator
    lines drawn between consecutive slots for visual clarity.

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame.
        seeds_df: The ``seeds_registry`` DataFrame, or ``None``.
        events_df: The ``iteration_events`` DataFrame, or ``None``.
        extras: Additional fitness/probability DataFrames.
        change_position_set: Set of ``(iteration, slot, position)`` tuples
            marking label-change cells.
        all_slots: Sorted list of all slot indices.
        window_iters: Filtered list of iterations within the user-selected range.
        batch_size: Number of seed positions per slot.
        color_by: The property to use for cell colouring.
        show_change_overlay: Whether to render diamond markers on change cells.
        it_min: Lower bound of the iteration range filter.
        it_max: Upper bound of the iteration range filter.
    """
    # Build the y-axis ordering with separator rows between slots.
    _has_seps = batch_size > 1 and len(all_slots) > 1
    y_order: list[str] = []  # ordered list of y-axis labels
    for i, slot in enumerate(all_slots):
        for pos in range(batch_size):
            y_order.append(f"{slot}:{pos}")
        if _has_seps and i < len(all_slots) - 1:
            y_order.append(f"__sep__{slot}")
    _y_tick_values = [y for y in y_order if not y.startswith("__sep__")]

    # Fast snapshot lookup.
    snap_lookup: dict[tuple[int, int], list[str]] = {
        (int(row["iteration"]), int(row["slot"])): _parse_ids(row["seed_ids"])
        for _, row in snapshots_df.iterrows()
    }  # ex. (0, 0): ["seedA", "seedB", "seedC"]

    # Expand each snapshot into individual seed-position rows.
    rows = []
    for it in window_iters:
        for si, slot in enumerate(all_slots):
            ids = snap_lookup.get((it, slot), [])
            # Pad or truncate to batch_size.
            padded = list(ids)[:batch_size] + [None] * max(0, batch_size - len(ids))
            for pos, did in enumerate(padded):
                rows.append(
                    {
                        "iteration": it,
                        "slot": slot,
                        "position": pos,
                        "display_id": did,
                        "y_label": f"{slot}:{pos}",
                        "has_change": (it, slot, pos) in change_position_set,
                    }
                )
            # Add separator placeholder row between slots.
            if _has_seps and si < len(all_slots) - 1:
                rows.append(
                    {
                        "iteration": it,
                        "slot": -1,
                        "position": -1,
                        "display_id": None,
                        "y_label": f"__sep__{slot}",
                        "has_change": False,
                    }
                )

    base = pd.DataFrame(rows)
    base["has_change"] = base["has_change"].astype(bool)
    base["display_id"] = base["display_id"].astype("string")
    base["display_id_str"] = base["display_id"].fillna("—")
    color_type = "nominal"

    # ── Compute colour values per seed position ─────────────────────────── #
    if color_by == "display_id":
        base["value"] = base["display_id"]
    elif color_by == "slot_age":
        ages = compute_slot_age(snapshots_df)[["iteration", "slot", "age"]]
        base = base.merge(ages, on=["iteration", "slot"], how="left")
        base["value"] = base["age"]
        color_type = "quantitative"
    elif color_by == "activity":
        activity = pd.DataFrame(columns=["iteration", "slot", "activity"])
        if events_df is not None and not events_df.empty:
            ev = events_df[(events_df["iteration"] >= it_min) & (events_df["iteration"] <= it_max)]
            sel = ev.loc[ev["event"] == "select", ["iteration", "slot"]].drop_duplicates()
            rep = ev.loc[ev["event"] == "replace", ["iteration", "slot"]].drop_duplicates()
            merged = sel.merge(rep, on=["iteration", "slot"], how="outer", indicator=True)
            merged["activity"] = (
                merged["_merge"]
                .map({"both": "selected+replaced", "left_only": "selected"})
                .fillna("replaced")
                .astype("string")
            )
            activity = merged[["iteration", "slot", "activity"]]
        base = base.merge(activity, on=["iteration", "slot"], how="left")
        base["value"] = base["activity"].astype("string").fillna("idle")
        base = base.drop(columns=["activity"], errors="ignore")
    elif color_by == "label_change":
        base["value"] = base["has_change"].map({True: "change", False: "no change"})
    elif color_by in ("fitness_val", "fitness_prob", "fitness_norm"):
        if color_by == "fitness_norm":
            src = extras["fitness_vals"]
            long = _wide_to_long(src, value_name="value")
            iter_min = long.groupby("iteration")["value"].transform("min")
            iter_max = long.groupby("iteration")["value"].transform("max")
            denom = (iter_max - iter_min).replace(0, 1)
            long["value"] = (long["value"] - iter_min) / denom
        else:
            src = extras["fitness_vals"] if color_by == "fitness_val" else extras["fitness_probs"]
            long = _wide_to_long(src, value_name="value")
        base = base.merge(
            long[["iteration", "slot", "value"]], on=["iteration", "slot"], how="left"
        )
        color_type = "quantitative"
    else:
        # Join seed-level property from the registry.
        if seeds_df is None or color_by not in seeds_df.columns:
            st.warning(f"Property '{color_by}' not available in seeds_registry.csv.")
            return
        reg = seeds_df[["display_id", color_by]].copy()
        reg["display_id"] = reg["display_id"].astype("string")
        base = base.merge(reg, on="display_id", how="left")
        base["value"] = base[color_by]
        if color_by in ("mutation_count", "created_iteration", "origin_number"):
            color_type = "quantitative"

    # Separate real data rows from visual separator rows.
    is_sep = base["y_label"].str.startswith("__sep__")
    main_data = base[~is_sep].copy()
    div_data = base[is_sep].copy()

    # ── Chart sizing ────────────────────────────────────────────────────── #
    n_it = len(window_iters)
    n_real = len(all_slots) * batch_size
    cell_w = max(3, min(28, 1400 // max(1, n_it)))
    cell_h = max(5, min(22, 700 // max(1, n_real)))
    sep_line_h = max(2, cell_h // 3)

    # ── Axis encodings ──────────────────────────────────────────────────── #
    _x = alt.X(
        "iteration:O",
        title="Iteration",
        axis=alt.Axis(labelAngle=0),
        scale=alt.Scale(domain=window_iters),
    )
    _y = alt.Y(
        "y_label:N",
        title="Slot : Position",
        sort=y_order,
        scale=alt.Scale(domain=y_order),
        axis=alt.Axis(values=_y_tick_values),
    )

    # ── Colour encoding selection ───────────────────────────────────────── #
    if color_by == "label_change":
        color_enc = alt.Color(
            "value:N",
            scale=alt.Scale(domain=["no change", "change"], range=["#2a2a2a", COLOR_CHANGE]),
            title="label_change",
        )
    elif color_by == "activity":
        color_enc = alt.Color(
            "value:N",
            scale=alt.Scale(
                domain=["idle", "selected", "replaced", "selected+replaced"],
                range=["#2a2a2a", COLOR_NEGATIVE, COLOR_POSITIVE, COLOR_WARN],
            ),
            title="activity",
        )
    elif color_type == "quantitative":
        color_enc = alt.Color("value:Q", scale=alt.Scale(scheme="viridis"), title=color_by)
    else:
        n_distinct = int(main_data["value"].nunique(dropna=True))
        color_enc = alt.Color(
            "value:N",
            scale=alt.Scale(scheme="category20"),
            title=color_by,
            legend=None if n_distinct > 25 else alt.Legend(),
        )

    # ── Build chart layers ──────────────────────────────────────────────── #
    layers = []

    # Thin separator bars between slots.
    if _has_seps and not div_data.empty:
        layers.append(
            alt.Chart(div_data).mark_rect(color="#505060", height=sep_line_h).encode(x=_x, y=_y)
        )

    # Main heatmap layer.
    layers.append(
        alt.Chart(main_data)
        .mark_rect(stroke="#0e1117", strokeWidth=0.3)
        .encode(
            x=_x,
            y=_y,
            color=color_enc,
            tooltip=[
                alt.Tooltip("iteration:O"),
                alt.Tooltip("slot:O"),
                alt.Tooltip("position:O"),
                alt.Tooltip("display_id_str:N", title="display_id"),
                alt.Tooltip("value:N", title=color_by),
                alt.Tooltip("has_change:N", title="label_change"),
            ],
        )
    )

    # Optional diamond overlay for label-change positions.
    if show_change_overlay:
        change_cells = main_data[main_data["has_change"]].copy()
        if not change_cells.empty:
            layers.append(
                alt.Chart(change_cells)
                .mark_point(
                    shape="diamond",
                    size=max(30, cell_w * cell_h * 0.35),
                    filled=True,
                    color=COLOR_CHANGE,
                    strokeWidth=1.2,
                    stroke="#fff",
                    opacity=0.92,
                )
                .encode(
                    x=_x,
                    y=_y,
                    tooltip=[
                        alt.Tooltip("iteration:O"),
                        alt.Tooltip("slot:O"),
                        alt.Tooltip("position:O"),
                        alt.Tooltip("display_id_str:N", title="display_id"),
                    ],
                )
            )

    st.altair_chart(
        alt.layer(*layers).properties(width=cell_w * n_it, height=cell_h * len(y_order)),
        width='stretch',
    )


# ═══════════════════════════════════════════════════════════════════════════ #
#  Tab 2 — Slot Dynamics & Turnover
# ═══════════════════════════════════════════════════════════════════════════ #
def render_slot_dynamics_tab(
    snapshots_df: pd.DataFrame,
    events_df: pd.DataFrame | None,
) -> None:
    """Renders the Slot Dynamics & Turnover tab.

    Visualizes how frequently each pool slot is replaced, how long individual
    seeds survive, and provides summary statistics on tenure and turnover.

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame with columns
            ``iteration``, ``slot``, and ``seed_ids``.
        events_df: The ``iteration_events`` DataFrame, or ``None``.
    """
    st.markdown("### Slot Dynamics & Turnover")
    st.markdown(
        "Analyses how frequently each pool slot is replaced and how long individual "
        "seeds survive. High-turnover slots indicate active exploration; long-tenured "
        "slots suggest the algorithm is protecting elite seeds."
    )

    turnover_df = compute_slot_turnover(snapshots_df)
    if turnover_df.empty:
        st.warning("No turnover data available.")
        return

    # ── Summary metrics ──────────────────────────────────────────────────── #
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total replacements", int(turnover_df["total_replacements"].sum()))
    c2.metric("Mean tenure (iters)", f"{turnover_df['mean_tenure'].mean():.1f}")
    c3.metric("Max tenure (any slot)", int(turnover_df["max_tenure"].max()))
    c4.metric("Slots never replaced", int((turnover_df["total_replacements"] == 0).sum()))

    # ── Replacements per slot bar chart ──────────────────────────────────── #
    st.markdown("#### Replacements Per Slot")
    st.caption(
        "Total number of times each pool slot was evicted and replaced with a new seed "
        "over the entire run. High bars = active exploration zones; low bars = stable elite slots."
    )
    st.altair_chart(
        alt.Chart(turnover_df)
        .mark_bar(color=COLOR_POSITIVE)
        .encode(
            x=alt.X("slot:O", title="Slot"),
            y=alt.Y("total_replacements:Q", title="Total Replacements"),
            tooltip=[
                "slot",
                "total_replacements",
                "mean_tenure",
                "max_tenure",
                "n_distinct_seeds",
            ],
        )
        .properties(width=700, height=280),
        width='stretch',
    )

    # ── Mean tenure per slot bar chart ───────────────────────────────────── #
    st.markdown("#### Mean Seed Tenure Per Slot")
    st.caption(
        "Average number of consecutive iterations a seed occupies a slot before being "
        "replaced. Longer tenure = seed was competitive enough to survive repeated selection rounds."
    )
    st.altair_chart(
        alt.Chart(turnover_df)
        .mark_bar(color=COLOR_NEGATIVE)
        .encode(
            x=alt.X("slot:O", title="Slot"),
            y=alt.Y("mean_tenure:Q", title="Mean Tenure (iterations)"),
            tooltip=["slot", "mean_tenure", "min_tenure", "max_tenure"],
        )
        .properties(width=700, height=250),
        width='stretch',
    )

    # ── Seed survival distribution histogram ─────────────────────────────── #
    st.markdown("#### Seed Survival Distribution")
    st.caption(
        "Distribution of per-seed lifetimes (iterations spent in the pool before eviction). "
        "Each bar represents exactly one lifetime value. "
        "A heavy right tail = a few long-lived elites dominate. "
        "High density at 1 = the pool churns very rapidly."
    )
    survival_df = compute_survival_curves(snapshots_df)
    if not survival_df.empty:
        lifetime_counts = (
            survival_df.groupby("lifetime")
            .size()
            .reset_index(name="seed_count")
            .sort_values("lifetime")
        )
        st.altair_chart(
            alt.Chart(lifetime_counts)
            .mark_bar(color=COLOR_ACCENT, opacity=0.8)
            .encode(
                x=alt.X(
                    "lifetime:O",
                    title="Lifetime (iterations)",
                    axis=alt.Axis(labelAngle=0),
                ),
                y=alt.Y("seed_count:Q", title="# Seeds"),
                tooltip=[
                    alt.Tooltip("lifetime:O", title="Lifetime (iterations)"),
                    alt.Tooltip("seed_count:Q", title="# Seeds"),
                ],
            )
            .properties(width=700, height=250),
            width='stretch',
        )

        # Survival summary metrics.
        c1, c2, c3 = st.columns(3)
        c1.metric("Median lifetime", f"{survival_df['lifetime'].median():.0f}")
        c2.metric("Mean lifetime", f"{survival_df['lifetime'].mean():.1f}")
        c3.metric("% one-iteration seeds", f"{(survival_df['lifetime'] == 1).mean() * 100:.1f}%")


# ═══════════════════════════════════════════════════════════════════════════ #
#  Tab 3 — Origin Dynamics
# ═══════════════════════════════════════════════════════════════════════════ #
def render_origin_dynamics_tab(
    snapshots_df: pd.DataFrame,
    seeds_df: pd.DataFrame | None,
) -> None:
    """Renders the Origin Dynamics tab.

    Tracks how seeds from each original resource (origin) enter, persist, and
    leave the pool over time. Provides diversity metrics, stacked composition
    charts, and a Gini coefficient trend.

    Args:
        snapshots_df: The ``pool_snapshots`` DataFrame.
        seeds_df: The ``seeds_registry`` DataFrame (must contain
            ``display_id`` and ``origin_number``), or ``None``.
    """
    st.markdown("### Origin Dynamics")
    st.markdown(
        "Tracks how seeds from each **original resource** (origin) enter, persist, and "
        "leave the pool. Maintained diversity means multiple origins remain active throughout "
        "the campaign. Rapid convergence to one origin may signal premature exploitation."
    )

    if seeds_df is None or seeds_df.empty:
        st.warning("`seeds_registry.csv` not available.")
        return

    origin_counts = compute_origin_pool_counts(snapshots_df, seeds_df)
    dominance_df = compute_origin_dominance(snapshots_df, seeds_df)

    if origin_counts.empty and dominance_df.empty:
        st.info("No origin data could be computed (check that `origin_number` is populated).")
        return

    # ── Pool diversity over time (distinct origin count) ─────────────────── #
    st.markdown("#### Pool Diversity Over Time")
    st.caption(
        "Number of distinct original resources (origins) represented in the pool at each "
        "iteration. A declining count signals genetic convergence."
    )
    if not origin_counts.empty:
        diversity = (
            origin_counts.groupby("iteration")["origin_number"]
            .nunique()
            .reset_index(name="n_unique_origins")
        )
        st.altair_chart(
            alt.Chart(diversity)
            .mark_line(color=COLOR_NEGATIVE, point=True, strokeWidth=2)
            .encode(
                x=alt.X("iteration:Q", title="Iteration"),
                y=alt.Y("n_unique_origins:Q", title="# Distinct origins in pool"),
                tooltip=["iteration:Q", "n_unique_origins:Q"],
            )
            .properties(height=200),
            width='stretch',
        )

    st.divider()

    # ── Slot-fraction dominance analysis ─────────────────────────────────── #
    if not origin_counts.empty:
        # Compute per-iteration fractions from seed-level counts (not slot majority vote).
        _oc = origin_counts.copy()
        _iter_totals = _oc.groupby("iteration")["seed_count"].transform("sum")
        _oc["fraction"] = _oc["seed_count"] / _iter_totals.replace(0, 1)

        # Aggregate per-iteration diversity metrics from seed-level fractions.
        diversity_per_iter = (
            _oc.groupby("iteration")
            .agg(
                n_distinct_origins=("origin_number", "nunique"),
                max_fraction=("fraction", "max"),
                gini=("fraction", lambda x: _gini(x.values)),
            )
            .reset_index()
        )

        # Maximum origin fraction line/area chart.
        st.markdown("#### Maximum Origin Slot-Fraction Over Time")
        st.caption(
            "Fraction of pool **slots** occupied by the single most dominant origin at each "
            "iteration. A value approaching 1.0 signals premature convergence to one "
            "original resource."
        )
        st.altair_chart(
            alt.Chart(diversity_per_iter)
            .mark_area(color=COLOR_WARN, opacity=0.4, line={"color": COLOR_WARN})
            .encode(
                x=alt.X("iteration:Q", title="Iteration"),
                y=alt.Y(
                    "max_fraction:Q",
                    title="Max Origin Fraction",
                    scale=alt.Scale(domain=[0, 1]),
                ),
                tooltip=["iteration", "max_fraction"],
            )
            .properties(width=700, height=220),
            width='stretch',
        )

        # Top-K stacked area chart showing origin composition.
        st.markdown("#### Origin Composition Over Time (Top-K Origins)")
        st.caption(
            "Relative pool-slot share of the top-K most common origins over time. "
            "A single band taking over = convergence; wide, stable stacking = maintained diversity."
        )
        top_k = st.slider(
            "Show top-K origins",
            min_value=3,
            max_value=32,
            value=8,
            key="topk_origins_slider",
        )

        origin_counts = compute_origin_pool_counts(snapshots_df, seeds_df)
        if not origin_counts.empty:
            # Compute total pool capacity from snapshots (all seed positions per iteration)
            n_slots = snapshots_df["slot"].nunique()
            batch_size = snapshots_df["seed_ids"].apply(lambda x: len(_parse_ids(x))).max()
            pool_capacity = n_slots * max(1, batch_size)

            origin_counts["fraction"] = origin_counts["seed_count"] / pool_capacity

            # Select top-K origins by total seed presence
            total_presence = (
                origin_counts.groupby("origin_number")["seed_count"]
                .sum()
                .nlargest(top_k)
                .index.tolist()
            )
            filtered = origin_counts[origin_counts["origin_number"].isin(total_presence)].copy()
            filtered["origin_str"] = filtered["origin_number"].astype(str)

            st.altair_chart(
                alt.Chart(filtered)
                .mark_area(opacity=0.7)
                .encode(
                    x=alt.X("iteration:Q", title="Iteration"),
                    y=alt.Y("fraction:Q", stack="zero", title="Pool Fraction"),
                    color=alt.Color(
                        "origin_str:N", scale=alt.Scale(scheme="category20"), title="Origin"
                    ),
                    tooltip=[
                        "iteration:Q",
                        "origin_str:N",
                        alt.Tooltip("seed_count:Q", title="Seed count"),
                        alt.Tooltip("fraction:Q", format=".3f", title="Fraction"),
                    ],
                )
                .properties(width=700, height=320),
                width='stretch',
            )
        else:
            st.info("No origin count data available.")

        # Gini coefficient of origin distribution over time.
        st.markdown("#### Gini Coefficient of Origin Distribution")
        st.caption(
            "Gini coefficient of slot-level origin fractions. "
            "**0** = all origins equally represented; **1** = one origin controls all slots. "
            "A rising Gini confirms accelerating convergence."
        )
        st.altair_chart(
            alt.Chart(diversity_per_iter)
            .mark_line(color=COLOR_ACCENT, strokeWidth=2)
            .encode(
                x=alt.X("iteration:Q", title="Iteration"),
                y=alt.Y("gini:Q", title="Gini Coefficient", scale=alt.Scale(domain=[0, 1])),
                tooltip=["iteration", "gini"],
            )
            .properties(width=700, height=200),
            width='stretch',
        )


# ═══════════════════════════════════════════════════════════════════════════ #
#  Tab 4 — Fitness & Selection Dynamics
# ═══════════════════════════════════════════════════════════════════════════ #
def render_fitness_dynamics_tab(
    extras: dict[str, pd.DataFrame],
    events_df: pd.DataFrame | None,
    snapshots_df: pd.DataFrame,
    seeds_df: pd.DataFrame | None,
) -> None:
    """Renders the Fitness & Selection Dynamics tab.

    Displays fitness distribution over time (with IQR bands), per-slot fitness
    trajectories with optional origin-turnover markers, selection concentration
    (Gini), entropy of selection probabilities, and a fitness-vs-slot-age
    scatter plot.

    Args:
        extras: Dictionary containing optional DataFrames keyed by
            ``"fitness_vals"``, ``"fitness_probs"``, ``"mutation_counts"``.
        events_df: The ``iteration_events`` DataFrame, or ``None``.
        snapshots_df: The ``pool_snapshots`` DataFrame.
        seeds_df: The ``seeds_registry`` DataFrame, or ``None``.
    """
    st.markdown("### Fitness & Selection Dynamics")
    st.markdown(
        "Shows how fitness values evolve across the pool, how concentrated selection "
        "pressure becomes over time, and which slots the GA favours most."
    )

    if "fitness_vals" not in extras and "fitness_probs" not in extras:
        st.warning("No fitness CSVs found (`fitness_vals.csv` / `fitness_probs.csv`).")
        return

    # ── Fitness distribution over time ──────────────────────────────────── #
    if "fitness_vals" in extras:
        st.markdown("#### Fitness Value Distribution Over Time")
        st.caption(
            "Evolution of pool fitness values. "
            "**Outer band** = [min, max] full range · "
            "**Inner band** = interquartile range (IQR) · "
            "**Solid line** = mean · **Dashed line** = median. "
            "A rising mean combined with a narrowing IQR indicates the GA is converging "
            "on a consistently fit population."
        )
        long_fv = _wide_to_long(extras["fitness_vals"], "fitness_val").dropna(
            subset=["fitness_val"]
        )
        all_iters_f = sorted(long_fv["iteration"].unique().tolist())

        # Iteration range slider for fitness charts.
        if len(all_iters_f) > 1:
            ff_min, ff_max = st.slider(
                "Iteration range",
                min_value=min(all_iters_f),
                max_value=max(all_iters_f),
                value=(min(all_iters_f), max(all_iters_f)),
                key="fit_range_slider",
            )
            long_fv_w = long_fv[(long_fv["iteration"] >= ff_min) & (long_fv["iteration"] <= ff_max)]
        else:
            long_fv_w = long_fv

        # Compute per-iteration statistics for the band chart.
        fv_stats = (
            long_fv_w.groupby("iteration")["fitness_val"]
            .agg(
                mean="mean",
                q25=lambda x: x.quantile(0.25),
                median="median",
                q75=lambda x: x.quantile(0.75),
                min="min",
                max="max",
            )
            .reset_index()
        )

        # Summary metrics for the final iteration.
        c1, c2, c3 = st.columns(3)
        if not fv_stats.empty:
            final_f = fv_stats.iloc[-1]
            c1.metric("Final mean fitness", f"{final_f['mean']:.5f}")
            c2.metric("Final max fitness", f"{final_f['max']:.5f}")
            c3.metric(
                "Final std fitness",
                f"{long_fv_w[long_fv_w['iteration'] == long_fv_w['iteration'].max()]['fitness_val'].std():.5f}",
            )

        # Layered band + line chart.
        area_full = (
            alt.Chart(fv_stats)
            .mark_area(opacity=0.15, color=COLOR_NEGATIVE)
            .encode(x="iteration:Q", y="min:Q", y2="max:Q")
        )
        area_iqr = (
            alt.Chart(fv_stats)
            .mark_area(opacity=0.3, color=COLOR_NEGATIVE)
            .encode(x="iteration:Q", y="q25:Q", y2="q75:Q")
        )
        mean_line = (
            alt.Chart(fv_stats)
            .mark_line(color=COLOR_NEGATIVE, strokeWidth=2)
            .encode(
                x=alt.X("iteration:Q", title="Iteration"),
                y=alt.Y("mean:Q", title="Fitness"),
                tooltip=[
                    "iteration:Q",
                    alt.Tooltip("mean:Q", format=".5f"),
                    alt.Tooltip("median:Q", format=".5f"),
                    alt.Tooltip("min:Q", format=".5f"),
                    alt.Tooltip("max:Q", format=".5f"),
                ],
            )
        )
        med_line = (
            alt.Chart(fv_stats)
            .mark_line(color=COLOR_WARN, strokeWidth=1.5, strokeDash=[4, 2])
            .encode(x="iteration:Q", y="median:Q")
        )
        st.altair_chart(
            (area_full + area_iqr + mean_line + med_line).properties(height=250),
            width='stretch',
        )

        # ── Per-slot fitness trajectories ────────────────────────────────── #
        st.markdown("#### Per-Slot Fitness Trajectories")
        st.caption(
            "Individual fitness evolution for each pool slot. "
            "**Volatile lines** = active replacement (the slot content changes often). "
            "**Flat, stable lines** = long-lived elite seeds that are rarely displaced. "
            "**◆ markers** sit on the line at the last iteration *before* a complete "
            "origin turnover — every seed in that batch was simultaneously replaced by "
            "seeds carrying a different origin."
        )

        all_slots_f = sorted(long_fv["slot"].unique().tolist())
        n_total_slots = len(all_slots_f)

        col_slider, col_check = st.columns([0.5, 0.5])
        with col_slider:
            n_slots_to_show = st.slider(
                "Number of slots to display",
                min_value=1,
                max_value=n_total_slots,
                value=min(4, n_total_slots),
                key="fitness_traj_slots_slider",
            )
        with col_check:
            show_turnover_markers = st.checkbox(
                "Show first-real-fitness after origin turnover (◆)",
                value=True,
                key="show_turnover_markers_cb",
                help=(
                    "When enabled, diamond markers are placed on the fitness line at the "
                    "first iteration where the slot was SELECTED AS PARENT after a complete "
                    "origin turnover. This is the iteration where the new seeds' coverage "
                    "contribution is actually measured (not a backup/mean placeholder)."
                ),
            )

        # Select slots from the beginning and end of the slot list for display.
        if n_slots_to_show >= n_total_slots:
            slots_to_show = all_slots_f
        else:
            n_first = (n_slots_to_show + 1) // 2
            n_last = n_slots_to_show - n_first
            first_slots = all_slots_f[:n_first]
            last_slots = all_slots_f[-n_last:] if n_last > 0 else []
            # Deduplicate while preserving order.
            slots_to_show = list(dict.fromkeys(first_slots + last_slots))

        traj_df = long_fv[long_fv["slot"].isin(slots_to_show)].copy()
        traj_df["slot_str"] = "slot " + traj_df["slot"].astype(str)

        if n_slots_to_show < n_total_slots:
            first_labels = [str(s) for s in all_slots_f[:n_first]]
            last_labels = [str(s) for s in (all_slots_f[-n_last:] if n_last > 0 else [])]
            st.caption(
                f"Showing slots: {', '.join(first_labels)}"
                + (f" … {', '.join(last_labels)}" if last_labels else "")
                + f"  (first {n_first} + last {n_last} of {n_total_slots} total)"
            )

        # Shared axis and colour encodings for trajectory chart.
        _tx = alt.X("iteration:Q", title="Iteration")
        _ty = alt.Y("fitness_val:Q", title="Fitness")
        _tc = alt.Color(
            "slot_str:N",
            scale=alt.Scale(scheme="category20"),
            title="Slot",
            legend=None if len(slots_to_show) > 12 else alt.Legend(),
        )

        line_layer = (
            alt.Chart(traj_df)
            .mark_line(opacity=0.6, strokeWidth=1.2)
            .encode(
                x=_tx,
                y=_ty,
                color=_tc,
                tooltip=[
                    alt.Tooltip("iteration:Q", title="Iteration"),
                    alt.Tooltip("slot_str:N", title="Slot"),
                    alt.Tooltip("fitness_val:Q", format=".5f", title="Fitness"),
                ],
            )
        )

        layers: list[alt.Chart] = [line_layer]

        # Optionally overlay diamonds at the first real fitness measurement after origin turnover.
        n_turnovers_shown = 0
        if show_turnover_markers:
            turnover_sel_df = compute_first_selection_after_origin_turnover(
                snapshots_df, seeds_df, events_df
            )
            if not turnover_sel_df.empty:
                # Filter to slots being displayed and rows where selection actually happened.
                tm = turnover_sel_df[  # turn-over markers
                    turnover_sel_df["slot"].isin(slots_to_show)
                    & turnover_sel_df["first_real_fitness_iteration"].notna()
                ].copy()

                if not tm.empty:
                    tm["iteration"] = tm["first_real_fitness_iteration"].astype(int)
                    tm["slot_str"] = "slot " + tm["slot"].astype(str)

                    # Join with fitness values to position markers on the line.
                    tm = tm.merge(
                        traj_df[["iteration", "slot", "slot_str", "fitness_val"]],
                        on=["iteration", "slot", "slot_str"],
                        how="left",
                    ).dropna(subset=["fitness_val"])

                    if not tm.empty:
                        n_turnovers_shown = len(tm)
                        marker_layer = (
                            alt.Chart(tm)
                            .mark_point(
                                shape="diamond",
                                size=100,
                                filled=True,
                                stroke="#ffffff",
                                strokeWidth=1.4,
                                opacity=0.95,
                            )
                            .encode(
                                x=_tx,
                                y=_ty,
                                color=_tc,
                                tooltip=[
                                    alt.Tooltip(
                                        "iteration:Q",
                                        title="First real fitness after turnover",
                                    ),
                                    alt.Tooltip("slot:N", title="Slot"),
                                    alt.Tooltip(
                                        "fitness_val:Q",
                                        format=".5f",
                                        title="Fitness (new batch coverage)",
                                    ),
                                    alt.Tooltip(
                                        "turnover_iteration:Q",
                                        title="Last iter with old seeds",
                                    ),
                                    alt.Tooltip(
                                        "replacement_iteration:Q",
                                        title="Iter new seeds arrived",
                                    ),
                                ],
                            )
                        )
                        layers.append(marker_layer)

        st.altair_chart(
            alt.layer(*layers).properties(height=280).resolve_scale(color="shared"),
            width='stretch',
        )

        if n_turnovers_shown:
            st.caption(
                f"**{n_turnovers_shown}** ◆ marker(s) shown — each marks the first iteration "
                f"where the slot was selected as parent **after** a complete origin turnover. "
                f"The fitness value at this point reflects the new seeds' actual coverage "
                f"contribution (not the backup/mean placeholder assigned at insertion time)."
            )

    st.divider()

    # ── Selection concentration (Gini coefficient) ──────────────────────── #
    if "fitness_probs" in extras:
        st.markdown("#### Selection Concentration (Gini Coefficient)")
        st.caption(
            "Gini coefficient of per-slot selection probabilities at each iteration. "
            "**Gini = 0** → uniform selection (pure exploration). "
            "**Gini = 1** → all probability mass on one slot (pure exploitation). "
            "A rising Gini signals that the GA is narrowing its focus to a few dominant slots."
        )
        gini_df = compute_gini_series(extras["fitness_probs"]).dropna(subset=["gini"])
        if not gini_df.empty:
            gc1, gc2 = st.columns(4)[:2]
            gc1.metric("Final Gini", f"{gini_df.iloc[-1]['gini']:.4f}")
            gc2.metric("Mean Gini", f"{gini_df['gini'].mean():.4f}")
            st.altair_chart(
                alt.Chart(gini_df)
                .mark_line(color=COLOR_POSITIVE, point=True, strokeWidth=2)
                .encode(
                    x=alt.X("iteration:Q", title="Iteration"),
                    y=alt.Y("gini:Q", title="Gini coefficient", scale=alt.Scale(domain=[0, 1])),
                    tooltip=["iteration:Q", alt.Tooltip("gini:Q", format=".4f")],
                )
                .properties(height=220),
                width='stretch',
            )

        # ── Selection probability entropy ──────────────────────────────────── #
        st.markdown(
            "#### Selection Probability Entropy",
            help=(
                "**How it is computed:** At each iteration, the per-slot selection "
                "probabilities (from `fitness_probs.csv`) are treated as a discrete "
                "probability distribution. Shannon entropy is calculated as "
                "H = −Σ p_i · log₂(p_i) over all slots with p_i > 0. "
                "The result is in bits. Maximum entropy equals log₂(N) where N is the "
                "number of slots (uniform distribution)."
            ),
        )
        st.caption(
            "Shannon entropy of per-slot selection probabilities. "
            "**High entropy** (near maximum) = near-uniform selection across all slots "
            "(exploration). "
            "**Low entropy** = selection concentrated on few slots (exploitation). "
            "The dashed line marks the theoretical maximum for uniform distribution."
        )

        # Compute Shannon entropy per iteration from selection probabilities.
        fp_long = _wide_to_long(extras["fitness_probs"], "fitness_prob")
        fp_long = fp_long[fp_long["fitness_prob"].notna() & (fp_long["fitness_prob"] > 0)].copy()

        fp_long["plogp"] = -fp_long["fitness_prob"] * np.log2(fp_long["fitness_prob"] + 1e-12)
        entropy_per_iter = (
            fp_long.groupby("iteration")["plogp"].sum().reset_index(name="entropy")
        )
        n_slots_fp = fp_long["slot"].nunique()
        max_entropy = np.log2(n_slots_fp) if n_slots_fp > 0 else 1

        ent_line = (
            alt.Chart(entropy_per_iter)
            .mark_line(color=COLOR_ACCENT, strokeWidth=2)
            .encode(
                x=alt.X("iteration:Q", title="Iteration"),
                y=alt.Y(
                    "entropy:Q",
                    title="Selection Entropy (bits)",
                    scale=alt.Scale(domain=[0, max_entropy]),
                ),
                tooltip=["iteration:Q", alt.Tooltip("entropy:Q", format=".3f")],
            )
        )
        # Horizontal dashed line at maximum entropy (uniform distribution).
        max_rule = (
            alt.Chart(pd.DataFrame({"y": [max_entropy]}))
            .mark_rule(strokeDash=[6, 3], color=COLOR_MUTED)
            .encode(y="y:Q")
        )
        st.altair_chart(
            (ent_line + max_rule).properties(height=200),
            width='stretch',
        )
        st.caption(
            f"Maximum entropy (uniform selection across all {n_slots_fp} slots) "
            f"= {max_entropy:.2f} bits."
        )

    # ── Fitness vs slot age scatter plot ──────────────────────────────────── #
    if "fitness_vals" in extras:
        st.markdown("#### Fitness vs Slot Age")
        st.caption(
            "Scatter of slot fitness vs slot age (consecutive unchanged iterations). "
            "**Positive Pearson r** = older (longer-tenured) slots tend to be fitter — "
            "incumbents dominate. "
            "**Negative r** = fresh mutants quickly outcompete their predecessors."
        )
        ages = compute_slot_age(snapshots_df)[["iteration", "slot", "age"]]
        long_fv3 = _wide_to_long(extras["fitness_vals"], "fitness_val")
        merged = ages.merge(long_fv3, on=["iteration", "slot"], how="inner").dropna(
            subset=["fitness_val"]
        )
        if not merged.empty:
            # Subsample for performance on large datasets.
            sample = merged.sample(min(len(merged), 8000), random_state=0)
            corr = float(sample["age"].corr(sample["fitness_val"]))
            st.metric(
                "Pearson r (age, fitness)",
                f"{corr:.3f}",
                help=(
                    "Pearson correlation coefficient between slot age and fitness value. "
                    "Computed as: r = cov(age, fitness) / (std(age) × std(fitness)) "
                    "over a sample of up to 8,000 (iteration, slot) observations. "
                    "+1 = older slots are fitter, −1 = younger slots are fitter, "
                    "0 = no linear relationship."
                ),
            )
            st.altair_chart(
                alt.Chart(sample)
                .mark_circle(opacity=0.35, size=16)
                .encode(
                    x=alt.X("age:Q", title="Slot age (consecutive unchanged iterations)"),
                    y=alt.Y("fitness_val:Q", title="Fitness value"),
                    color=alt.Color("slot:Q", scale=alt.Scale(scheme="viridis"), title="Slot"),
                    tooltip=[
                        "iteration:Q",
                        "slot:Q",
                        "age:Q",
                        alt.Tooltip("fitness_val:Q", format=".5f"),
                    ],
                )
                .properties(height=280, title=f"Fitness vs slot age  (Pearson r = {corr:.3f})"),
                width='stretch',
            )


# ═══════════════════════════════════════════════════════════════════════════ #
#  Tab 5 — Mutation Analysis
# ═══════════════════════════════════════════════════════════════════════════ #
def render_mutation_analysis_tab(
    seeds_df: pd.DataFrame | None,
    defectcorpus_df: pd.DataFrame | None,
) -> None:
    """Renders the Mutation Analysis tab.

    Breaks down mutation operator usage frequency, identifies failed/identity
    mutations, and cross-references mutation operators with oracle label changes
    to assess operator effectiveness.

    Args:
        seeds_df: The ``seeds_registry`` DataFrame (must contain
            ``mutation_name``), or ``None``.
        defectcorpus_df: The ``defectcorpus.csv`` DataFrame (may contain
            ``Last_Mutation``), or ``None``.
    """
    st.markdown("### Mutation Analysis")
    st.markdown(
        "Breaks down which mutation operators are used most often and which operators "
        "are most effective at exposing oracle defects."
    )

    if seeds_df is None or seeds_df.empty:
        st.warning("`seeds_registry.csv` not available.")
        return

    MUT_COL = "mutation_name"

    # ── Mutation type frequency bar chart ────────────────────────────────── #
    st.markdown("#### Mutation Type Frequency")
    st.caption(
        "Total number of times each mutation operator was used across all registered seeds. "
        "Reveals whether the operator budget is balanced or dominated by a few operators."
    )
    if MUT_COL in seeds_df.columns:
        vc = seeds_df[MUT_COL].dropna().value_counts()
        mut_counts = pd.DataFrame({"mutation": vc.index, "frequency": vc.values})
        mut_counts = mut_counts[mut_counts["mutation"].str.strip() != ""]
        if not mut_counts.empty:
            n_bars = len(mut_counts)
            bar_height = max(250, n_bars * 36)
            st.altair_chart(
                alt.Chart(mut_counts)
                .mark_bar()
                .encode(
                    x=alt.X("frequency:Q", title="Number of times used"),
                    y=alt.Y(
                        "mutation:N",
                        sort="-x",
                        title=None,
                        axis=alt.Axis(labelLimit=400, labelFontSize=12),
                    ),
                    color=alt.Color(
                        "mutation:N", scale=alt.Scale(scheme="category20"), legend=None
                    ),
                    tooltip=["mutation:N", "frequency:Q"],
                )
                .properties(height=bar_height, width=450),
                width='stretch',
            )
        else:
            st.info("No mutation type data in seeds_registry.")
    else:
        st.info(f"Column `{MUT_COL}` not found in seeds_registry.csv.")

    # ── IdentityBackup (mutation failure) rate ───────────────────────────── #
    if MUT_COL in seeds_df.columns:
        identity_seeds = seeds_df[seeds_df[MUT_COL].str.contains("IdentityBackup", na=False)]
        if not identity_seeds.empty:
            st.markdown("#### Mutation Failure Rate (IdentityBackup)")
            st.caption(
                "Seeds whose last mutation was an IdentityBackup — meaning the operator "
                "failed to produce a novel output and fell back to returning the parent "
                "unchanged. High rates signal operator exhaustion or adversarial input "
                "resistance."
            )
            n_id = len(identity_seeds)
            n_tot = len(seeds_df[seeds_df[MUT_COL].notna()])
            st.metric(
                "Failed / identity-backup mutations",
                f"{n_id} ({n_id / n_tot * 100:.1f}%)" if n_tot else str(n_id),
            )

    st.divider()

    # ── Defect-causing mutations (cross-referenced with defectcorpus) ──────── #
    if defectcorpus_df is not None and not defectcorpus_df.empty:
        st.markdown("#### Mutations Associated with Label changes")

        LAST_MUT_COL = "Last_Mutation"
        if LAST_MUT_COL in defectcorpus_df.columns:
            # Count label changes per mutation operator.
            vc_change = defectcorpus_df[LAST_MUT_COL].dropna().value_counts()
            change_muts = pd.DataFrame(
                {"mutation": vc_change.index, "change_count": vc_change.values}
            )
            change_muts = change_muts[change_muts["mutation"].str.strip() != ""]

            if not change_muts.empty:
                # Compute per-operator change rate if overall counts are available.
                if MUT_COL in seeds_df.columns:
                    vc_all = seeds_df[MUT_COL].dropna().value_counts()
                    all_app = pd.DataFrame(
                        {"mutation": vc_all.index, "total_applications": vc_all.values}
                    )
                    change_rate = change_muts.merge(all_app, on="mutation", how="left")
                    change_rate["change_rate"] = (
                        change_rate["change_count"] / change_rate["total_applications"]
                    )
                else:
                    change_rate = change_muts.copy()
                    change_rate["total_applications"] = np.nan
                    change_rate["change_rate"] = np.nan

                col3, col4 = st.columns(2)
                with col3:
                    st.caption(
                        "**Raw change count per mutation operator:** how many label changes "
                        "were discovered immediately after each operator was applied."
                    )
                    n_change_bars = len(change_rate)
                    st.altair_chart(
                        alt.Chart(change_rate)
                        .mark_bar()
                        .encode(
                            x=alt.X("change_count:Q", title="Label changes caused"),
                            y=alt.Y(
                                "mutation:N",
                                sort="-x",
                                title=None,
                                axis=alt.Axis(labelLimit=400, labelFontSize=11),
                            ),
                            color=alt.Color(
                                "mutation:N",
                                scale=alt.Scale(scheme="category20"),
                                legend=None,
                            ),
                            tooltip=[
                                "mutation:N",
                                "change_count:Q",
                                alt.Tooltip("change_rate:Q", format=".4f"),
                            ],
                        )
                        .properties(
                            height=max(200, n_change_bars * 36),
                            width=350,
                            title="Raw label-change yield per operator",
                        ),
                        width='stretch',
                    )

                with col4:
                    rate_data = change_rate.dropna(subset=["change_rate"])
                    if not rate_data.empty:
                        st.caption(
                            "**Change rate = label changes / applications.** "
                            "Normalises for how often each operator is used."
                        )
                        n_rate_bars = len(rate_data)
                        st.altair_chart(
                            alt.Chart(rate_data)
                            .mark_bar()
                            .encode(
                                x=alt.X("change_rate:Q", title="Label Changes / applications"),
                                y=alt.Y(
                                    "mutation:N",
                                    sort="-x",
                                    title=None,
                                    axis=alt.Axis(labelLimit=400, labelFontSize=11),
                                ),
                                color=alt.Color(
                                    "mutation:N",
                                    scale=alt.Scale(scheme="category20"),
                                    legend=None,
                                ),
                                tooltip=[
                                    "mutation:N",
                                    alt.Tooltip("change_rate:Q", format=".4f"),
                                    "total_applications:Q",
                                ],
                            )
                            .properties(
                                height=max(200, n_rate_bars * 36),
                                width=350,
                                title="Label change rate per operator (effectiveness)",
                            ),
                            width='stretch',
                        )


# ═══════════════════════════════════════════════════════════════════════════ #
#  Streamlit entry point
# ═══════════════════════════════════════════════════════════════════════════ #
def main() -> None:
    """Application entry point.

    Configures the Streamlit page, loads the selected MLflow run's seed-pool
    artifacts, computes derived data, and renders all visualization tabs.
    """
    st.set_page_config(layout="wide")
    st.title("🏊 Seed Pool")

    # Retrieve the active run ID from shared state or session.
    run_id = get_global_store().get("current_run_id") or st.session_state.get("loaded_run_id")
    if not run_id:
        st.error("No run selected. Please load a run in Overview first.")
        st.stop()

    if not is_analytics_enabled(run_id):
        st.info(
            "Seed Pool analytics are not available for this run. "
            "Enable `analytics: true` in the campaign configuration to use this page."
        )
        st.stop()

    # Load all seed-pool artifacts from MLflow only when analytics is enabled.
    data = load_seedpool_artifacts(run_id)
  
    if data is None:
        st.warning("No `seedpool/` artifact directory found for this run.")
        st.stop()

    snapshots_df = data.get("pool_snapshots")
    if snapshots_df is None or snapshots_df.empty:
        st.warning("No `pool_snapshots.csv` found. Enable seed-pool logging to use this page.")
        st.stop()

    # Extract optional DataFrames.
    seeds_df = data.get("seeds_registry")
    events_df = data.get("iteration_events")
    defectcorpus_df = data.get("defectcorpus")
    extras = {k: data[k] for k in ("fitness_vals", "fitness_probs", "mutation_counts") if k in data}

    # Pre-compute label change positions (shared across tabs).
    change_df = compute_label_change_positions(defectcorpus_df, events_df)

    # ── Tabs ────────────────────────────────────────────────────────────── #
    (tab_timeline, tab_slots, tab_origins, tab_fitness, tab_mutations) = st.tabs(
        [
            "📊 Pool Timeline",
            "🔄 Slot Dynamics",
            "🌳 Origin Dynamics",
            "💪 Fitness & Selection",
            "🧬 Mutation Analysis",
        ]
    )

    with tab_timeline:
        render_timeline(snapshots_df, events_df, seeds_df, extras, change_df)

    with tab_slots:
        render_slot_dynamics_tab(snapshots_df, events_df)

    with tab_origins:
        render_origin_dynamics_tab(snapshots_df, seeds_df)

    with tab_fitness:
        render_fitness_dynamics_tab(extras, events_df, snapshots_df, seeds_df)

    with tab_mutations:
        render_mutation_analysis_tab(seeds_df, defectcorpus_df)


if __name__ == "__main__":
    main()
