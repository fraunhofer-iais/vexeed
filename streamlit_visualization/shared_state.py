"""Shared application state and artifact loading utilities for the Streamlit dashboard.

This module provides the global state store, MLflow artifact loading helpers,
and a cached run-data aggregation function used across all pages of the fuzzing
campaign analysis dashboard. It is the single source of truth for the currently
selected MLflow run and all downloaded artifact DataFrames.

## Key Components

| Symbol | Role |
|---|---|
| `get_global_store()` | `@st.cache_resource` singleton dict holding cross-page application state |
| `get_run_data_cached()` | `@st.cache_data` function that downloads and aggregates all artifacts for a run |
| `set_current_run()` | Updates the global store with the selected run ID and name |
| `set_tracking_uri_if_available()` | Configures MLflow tracking URI from the store, `MLFLOW_TRACKING_URI`, or the per-user `fuzz-mlflow-<user>` container |
| `extract_mutation_type()` | Extracts the last hyphen-delimited segment from a mutation label |
| `get_cached_run_and_repo()` | Resolves + caches a run's `ArtifactRepository`, reused for every download |
| `download_artifact()` | The single, bounded, logged download entry point used by every page |
| `check_artifact_exists()` | Cheap existence check (metadata listing only, no file transfer) |

## Why artifact loading used to be slow

Every call to `mlflow.artifacts.download_artifacts(run_id=..., artifact_path=...)`
independently re-resolves ``run_id -> artifact_uri`` (a REST round trip) and
builds a brand new `ArtifactRepository` (fresh HTTP session / S3 client /
auth handshake) *before* transferring a single byte. A single "Load data"
click used to touch ~6 different artifacts this way, each paying that setup
cost again. `get_cached_run_and_repo()` now resolves the run and builds the
repository **once per run** and every subsequent download reuses it.

On top of that, `time/results.prof` and `mutation_errors/mutation_errors.json`
- exactly the artifacts most likely to be large - used to be downloaded in
full just to populate an availability badge. They are now only checked for
*existence* (a cheap metadata listing call) here; the real bytes are fetched
lazily, on demand, by the pages that actually need them (see
`streamlit_visualization/1_Overview.py`).

## Global Store Schema

```text
get_global_store() → Dict
  ├── current_run_id        str | None     Currently selected MLflow run ID
  ├── current_run_name      str | None     Human-readable run name
  ├── runtime_per_run       Dict[str, str] Per-run runtime duration strings
  ├── tracking_uri          str | None     MLflow tracking URI (overrides env)
  ├── version               int            Incremented on every selection change
  └── error_variable_name   str            Display label for error candidates
```

## Artifact Registry

```text
ARTIFACT_FILES
  ├── errors_fuzz      defectcorpus/defectcorpus.csv
  ├── model_coverage   coverage/coverage.csv
  ├── input_coverage   input_space_coverage/input_space_coverage.csv
  └── profile          time/results.prof

ARTIFACT_FOLDERS
  └── shap             shap_values/
```

## Data Loading Pipeline

```text
get_run_data_cached(run_id)
  ├── get_cached_run_and_repo(run_id)      # resolve run + build/reuse ArtifactRepository (ONCE)
  ├── _list_top_level_artifacts()          # single listing call, build path_map
  │
  ├── ThreadPoolExecutor (CSV downloads run CONCURRENTLY, each via download_artifact):
  │     ├── defectcorpus.csv
  │     ├── coverage.csv
  │     └── input_space_coverage.csv
  │
  ├── check_artifact_exists(profile)       # cheap listing check, NO download
  ├── _folder_exists(shap_values)          # from path_map, free
  └── _process_mutations(error_df)
```

## Logging

Every repository resolution, listing call, and download logs its own timing
(and, for successful downloads, the transferred size) at INFO level through
a logger named ``streamlit_visualization.shared_state``. This makes it easy
to see in the terminal *exactly* which artifact is slow (e.g. a genuinely
large file vs. a slow/unreachable tracking server) instead of just observing
"Load data" hanging with no explanation.

## Caching

| Function | Cache type | TTL |
|---|---|---|
| `get_global_store()` | `@st.cache_resource` | Lifetime of the Streamlit server |
| `get_run_data_cached()` | `@st.cache_data` | 30 minutes (1 800 s) |
| `get_cached_run_and_repo()` | plain module-level dict | Lifetime of the Streamlit server process |

The cache for `get_run_data_cached` can be manually invalidated by calling
`get_run_data_cached.clear()`, which the favorites-save flow does after
writing an updated `defectcorpus.csv` back to MLflow.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout
from typing import Any

import mlflow
import pandas as pd
import streamlit as st
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
from mlflow.tracking import MlflowClient

# ============================================================================
# Logging
# ============================================================================

logger = logging.getLogger("streamlit_visualization.shared_state")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S")
    )
    logger.addHandler(_handler)
    logger.propagate = False


def _short(run_id: str) -> str:
    """Truncate a run ID for compact log lines."""
    return (run_id or "")[:8]


# ============================================================================
# Configuration
# ============================================================================

ARTIFACT_FILES = {
    "errors_fuzz": "defectcorpus/defectcorpus.csv",
    "model_coverage": "coverage/coverage.csv",
    "input_coverage": "input_space_coverage/input_space_coverage.csv",
    "profile": "time/results.prof",
}

ARTIFACT_FOLDERS = {
    "shap": "shap_values",
}

CSV_DOWNLOAD_TIMEOUT = 30.0
EXISTENCE_CHECK_TIMEOUT = 10.0

# Shared worker pool used by every `download_artifact()` / `check_artifact_exists()`
# call across the whole app (both this module and the individual pages). A
# single persistent pool avoids the (small but needless) overhead of spinning
# up/tearing down a new ThreadPoolExecutor for every artifact and lets
# multiple artifacts for the same or different runs transfer truly in
# parallel.
_IO_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="artifact-io")


# ============================================================================
# Global Store
# ============================================================================


@st.cache_resource(show_spinner=False)
def get_global_store() -> dict[str, Any]:
    """
    Get the global application state store.

    Returns:
        Dictionary containing global state including current run info,
        tracking URI, and other shared configuration.
    """
    return {
        "current_run_id": None,  # str | None
        "current_run_name": None,  # str | None
        "runtime_per_run": {},  # dict[run_id] -> runtime str
        "tracking_uri": None,  # str | None
        "version": 0,  # increment on any selection/runtime change
        "error_variable_name": "Error Candidate",  # Set global name for error candidates/potential defects
    }


def set_current_run(run_id: str, run_name: str | None, runtime: str | None = None) -> None:
    """
    Set the currently selected run in the global store.

    Args:
        run_id: The MLflow run ID.
        run_name: Human-readable run name (uses truncated ID if not provided).
        runtime: Optional runtime duration string.
    """
    store = get_global_store()
    store["current_run_id"] = run_id
    store["current_run_name"] = run_name or (run_id[:8] if run_id else None)
    if runtime is not None:
        store["runtime_per_run"][run_id] = runtime
    store["version"] += 1


def _get_tracking_uri() -> str | None:
    """
    Get the MLflow tracking URI from available sources.

    Returns:
        Tracking URI string or None if not found.
    """
    store = get_global_store()

    uri = store.get("tracking_uri")
    if uri:
        return uri

    env_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri

    # Multi-user hosts run one MLflow container per user, named fuzz-mlflow-<user>.
    username = os.getenv("USERNAME") or os.getenv("USER")
    if username:
        return f"http://fuzz-mlflow-{username}:5005/"

    return None


def set_tracking_uri_if_available() -> None:
    """
    Configure MLflow tracking URI from available sources.

    Tries the following sources in order:
    1. Global store tracking_uri
    2. MLFLOW_TRACKING_URI environment variable (set by docker-compose)
    3. The per-user MLflow container ``fuzz-mlflow-<user>`` used on multi-user
       hosts, with the user taken from USERNAME/USER

    """
    uri = _get_tracking_uri()
    if uri:
        try:
            mlflow.set_tracking_uri(uri)
        except Exception:
            pass


# ============================================================================
# Utility Functions
# ============================================================================


def extract_mutation_type(label: str) -> str:
    """
    Extract the mutation type from a mutation label.

    The mutation type is the last part of the string after the final hyphen.

    Examples:
        - "TargetedTextMutation-Paraphrase" -> "paraphrase"
        - "BuiltInTextMutation-Synonym" -> "synonym"
        - "Something-Else-Insert" -> "insert"

    Args:
        label: Raw mutation label string.

    Returns:
        Lower-case mutation type, or "unknown" if extraction fails.
    """
    text = str(label or "").strip()
    if not text:
        return "unknown"

    last_part = text.rsplit("-", 1)[-1].strip()
    if not last_part:
        return "unknown"

    return last_part.lower()


def _normalize_path(path: str) -> str:
    """
    Normalize an artifact path for consistent comparison.

    Args:
        path: The artifact path to normalize.

    Returns:
        Normalized lowercase path string.
    """
    if not path:
        return ""
    return path.replace("\\", "/").strip("/").lower()


# ============================================================================
# Artifact Repository Caching
# ============================================================================

# Cache of (Run, ArtifactRepository) per run_id, shared by every page/module
# in the process. Building an ArtifactRepository involves resolving the run's
# artifact_uri (a REST round trip) and, for remote backends, establishing a
# storage client/session - work that used to be repeated for every single
# artifact download. Caching it once per run and reusing it for all
# subsequent downloads/listing calls is the single biggest speed win here.
_RUN_REPO_CACHE: dict[str, tuple[Any, Any]] = {}
_RUN_REPO_LOCK = threading.Lock()


def get_cached_run_and_repo(run_id: str) -> tuple[Any, Any]:
    """
    Resolve (and cache) the `Run` object and its `ArtifactRepository`.

    The repository is built from the run's own `artifact_uri`, exactly like
    `mlflow.artifacts.download_artifacts(run_id=...)` does internally - the
    difference is that here it happens **once** per run and is reused by
    every later call (`download_artifact`, `check_artifact_exists`,
    `_list_top_level_artifacts`, and equivalents in other pages), instead of
    being rebuilt from scratch for every individual artifact.

    Args:
        run_id: The MLflow run ID.

    Returns:
        Tuple of `(run, artifact_repository)`.

    Raises:
        Exception: Propagated if the run cannot be resolved (e.g. it does
            not exist or the tracking server is unreachable).
    """
    cached = _RUN_REPO_CACHE.get(run_id)
    if cached is not None:
        return cached

    with _RUN_REPO_LOCK:
        cached = _RUN_REPO_CACHE.get(run_id)
        if cached is not None:
            return cached

        set_tracking_uri_if_available()
        t0 = time.perf_counter()
        client = MlflowClient()
        run = client.get_run(run_id)
        repo = get_artifact_repository(run.info.artifact_uri)
        elapsed = time.perf_counter() - t0

        logger.info(
            "Resolved artifact repository for run=%s in %.2fs (artifact_uri=%s) "
            "- will be reused for every subsequent download/listing on this run",
            _short(run_id),
            elapsed,
            run.info.artifact_uri,
        )
        _RUN_REPO_CACHE[run_id] = (run, repo)
        return run, repo


# ============================================================================
# Bounded, Logged Artifact I/O
# ============================================================================


def download_artifact(
    run_id: str,
    artifact_path: str,
    timeout: float,
    *,
    label: str | None = None,
) -> str | None:
    """
    Download a single artifact (file or folder), bounded by ``timeout``.

    This is the **one** download entry point used everywhere in the app
    (previously there were several near-duplicate helpers, some bounded,
    some not). It reuses the cached `ArtifactRepository` for the run
    (see `get_cached_run_and_repo`) so no redundant run-resolution round
    trip is paid per artifact, and logs how long the transfer took (and how
    big the result was) so slow downloads are easy to diagnose from the
    server logs instead of just looking like "Load data" hanging.

    Args:
        run_id: The MLflow run ID containing the artifact.
        artifact_path: Path to the artifact within the run (file or folder).
        timeout: Maximum number of seconds to wait for the download.
        label: Optional human-readable label used in log lines (defaults to
            ``artifact_path``).

    Returns:
        Local filesystem path to the downloaded artifact, or None on
        timeout/failure.
    """
    label = label or artifact_path
    t0 = time.perf_counter()

    try:
        _, repo = get_cached_run_and_repo(run_id)
    except Exception as exc:
        logger.warning(
            "✗ %-32s run=%s: could not resolve artifact repository (%s)",
            label,
            _short(run_id),
            exc,
        )
        return None

    logger.info("↓ %-32s run=%s: downloading (timeout=%.0fs)", label, _short(run_id), timeout)
    fut = _IO_EXECUTOR.submit(repo.download_artifacts, artifact_path)
    try:
        local_path = fut.result(timeout=timeout)
    except FutTimeout:
        elapsed = time.perf_counter() - t0
        logger.warning(
            "⏱ %-32s run=%s: TIMED OUT after %.1fs (download keeps running in the "
            "background but this call gives up waiting on it)",
            label,
            _short(run_id),
            elapsed,
        )
        return None
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        logger.warning(
            "✗ %-32s run=%s: failed after %.1fs (%s)", label, _short(run_id), elapsed, exc
        )
        return None

    elapsed = time.perf_counter() - t0
    if not local_path or not os.path.exists(local_path):
        logger.warning(
            "✗ %-32s run=%s: download returned no file after %.2fs", label, _short(run_id), elapsed
        )
        return None

    try:
        if os.path.isfile(local_path):
            size_kb = os.path.getsize(local_path) / 1024
            logger.info(
                "✓ %-32s run=%s: downloaded %.1f KB in %.2fs (%.1f KB/s)",
                label,
                _short(run_id),
                size_kb,
                elapsed,
                size_kb / elapsed if elapsed > 0 else 0.0,
            )
        else:
            logger.info(
                "✓ %-32s run=%s: downloaded folder in %.2fs -> %s",
                label,
                _short(run_id),
                elapsed,
                local_path,
            )
    except OSError:
        pass

    return local_path


def check_artifact_exists(
    run_id: str, artifact_path: str, timeout: float = EXISTENCE_CHECK_TIMEOUT
) -> bool:
    """
    Cheaply check whether an artifact exists, WITHOUT downloading it.

    Uses a metadata listing call against the artifact's parent folder rather
    than transferring the file itself. This is what lets the dashboard show
    an "available" badge for potentially large artifacts (profiler output,
    mutation-failure logs) without paying for a full download just to render
    that badge - the actual bytes are only fetched later, on demand.

    Args:
        run_id: The MLflow run ID.
        artifact_path: Path to the artifact within the run.
        timeout: Maximum number of seconds to wait for the listing call.

    Returns:
        True if an artifact with that exact path exists, False otherwise
        (including on any error or timeout).
    """
    parent = os.path.dirname(artifact_path)
    name = os.path.basename(artifact_path)
    t0 = time.perf_counter()

    try:
        _, repo = get_cached_run_and_repo(run_id)
    except Exception as exc:
        logger.info(
            "Existence check for %s (run=%s) skipped: %s", artifact_path, _short(run_id), exc
        )
        return False

    fut = _IO_EXECUTOR.submit(repo.list_artifacts, parent or None)
    try:
        items = fut.result(timeout=timeout)
    except FutTimeout:
        logger.info(
            "Existence check for %-32s run=%s: TIMED OUT after %.1fs",
            artifact_path,
            _short(run_id),
            timeout,
        )
        return False
    except Exception as exc:
        logger.info(
            "Existence check for %-32s run=%s failed: %s", artifact_path, _short(run_id), exc
        )
        return False

    elapsed = time.perf_counter() - t0
    exists = any(os.path.basename(getattr(it, "path", "")) == name for it in items)
    logger.info(
        "Checked existence of %-32s run=%s: %s (%.2fs, no download)",
        artifact_path,
        _short(run_id),
        "found" if exists else "missing",
        elapsed,
    )
    return exists


# ============================================================================
# Artifact Listing
# ============================================================================


def _list_top_level_artifacts(run_id: str) -> dict[str, str]:
    """
    List top-level artifact folders for a run.

    Only lists the first level of artifacts due to MLflow API limitations
    that can cause 404 errors when recursively listing subdirectories. Uses
    the cached `ArtifactRepository` for the run rather than a fresh
    tracking-server round trip.

    Args:
        run_id: The run ID to list artifacts for.

    Returns:
        Dictionary mapping normalized paths to original paths.
    """
    path_map: dict[str, str] = {}
    t0 = time.perf_counter()

    try:
        _, repo = get_cached_run_and_repo(run_id)
        fut = _IO_EXECUTOR.submit(repo.list_artifacts, None)
        items = fut.result(timeout=EXISTENCE_CHECK_TIMEOUT)
        for item in items:
            original_path = getattr(item, "path", None)
            if original_path:
                original_path = str(original_path)
                path_map[_normalize_path(original_path)] = original_path
        logger.info(
            "Listed %d top-level artifact(s) for run=%s in %.2fs",
            len(path_map),
            _short(run_id),
            time.perf_counter() - t0,
        )
    except Exception as exc:
        logger.info("Failed to list top-level artifacts for run=%s: %s", _short(run_id), exc)

    return path_map


def _folder_exists(path_map: dict[str, str], folder_name: str) -> bool:
    """
    Check if a folder exists in the artifact listing.

    Args:
        path_map: Dictionary of normalized paths from artifact listing.
        folder_name: Name of the folder to check.

    Returns:
        True if the folder exists, False otherwise.
    """
    return _normalize_path(folder_name) in path_map


# ============================================================================
# CSV Parsing
# ============================================================================


def _parse_csv(local_path: str) -> pd.DataFrame | None:
    """
    Parse a downloaded CSV file, trying semicolon then comma delimiters.

    Args:
        local_path: Local filesystem path to the CSV file.

    Returns:
        DataFrame if parsing succeeds, None otherwise.
    """
    try:
        df = pd.read_csv(local_path, delimiter=";")
        if df.empty or len(df.columns) <= 1:
            df = pd.read_csv(local_path, delimiter=",")
        return df
    except Exception:
        return None


# ============================================================================
# Mutation Processing
# ============================================================================


def _process_mutations(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    Process mutation types from an error DataFrame.

    Extracts mutation types from the Last_Mutation or mutation column
    and returns information about available mutation types.

    Args:
        df: DataFrame containing mutation data.

    Returns:
        Tuple of (has_mutation_types, sorted_mutation_types_list).
    """
    if df is None or df.empty:
        return False, []

    # Normalize column name
    if "Last_Mutation" not in df.columns and "mutation" in df.columns:
        try:
            df["Last_Mutation"] = df["mutation"].astype(str)
        except Exception:
            return False, []

    if "Last_Mutation" not in df.columns:
        return False, []

    # Extract mutation types
    try:
        df["mutation_type"] = df["Last_Mutation"].apply(extract_mutation_type)
    except Exception:
        df["mutation_type"] = "unknown"
        return False, []

    # Get valid mutation types
    valid_mask = df["mutation_type"] != "unknown"
    has_types = bool(valid_mask.any())

    types_list: list[str] = []
    if has_types:
        types_list = sorted(
            t for t in df.loc[valid_mask, "mutation_type"].dropna().unique() if t and t != "unknown"
        )

    return has_types, types_list


# ============================================================================
# Main Data Loading
# ============================================================================


@st.cache_data(show_spinner=False, ttl=1800)
def get_run_data_cached(run_id: str) -> dict[str, Any]:
    """
    Load and cache all artifacts for a run.

    Loads error data, coverage data, and checks for profile and SHAP values.
    The three CSV artifacts are downloaded **concurrently** (via a single
    shared, cached `ArtifactRepository` for the run - see
    `get_cached_run_and_repo`) instead of one after another, and the
    profiler output is only checked for *existence*, never downloaded here -
    its actual bytes are fetched lazily by whichever page needs them.

    Results are cached for 30 minutes (1800 seconds).

    Args:
        run_id: The MLflow run ID to load data for.

    Returns:
        Dictionary containing:
            - error_df: DataFrame of fuzzing errors (or None)
            - model_coverage_df: DataFrame of model coverage (or None)
            - input_coverage_df: DataFrame of input coverage (or None)
            - has_profile: Boolean indicating if a profile artifact exists
              (existence-only check, no download - see `download_artifact`
              in the page that renders the Profiling tab for the actual fetch)
            - shap_values_in_mlflow: Boolean indicating if SHAP folder exists
            - has_mutation_types: Boolean indicating if mutations have types
            - mutation_types: List of available mutation type strings

    """
    overall_start = time.perf_counter()
    set_tracking_uri_if_available()

    # Initialize result with defaults
    result: dict[str, Any] = {
        "error_df": None,
        "model_coverage_df": None,
        "input_coverage_df": None,
        "has_profile": False,
        "shap_values_in_mlflow": False,
        "has_mutation_types": False,
        "mutation_types": [],
    }

    # Resolve the run + build/reuse its ArtifactRepository once; also serves
    # as the "does this run exist" check that used to be a separate call.
    try:
        get_cached_run_and_repo(run_id)
    except Exception as exc:
        logger.warning("Run %s could not be resolved: %s", _short(run_id), exc)
        return result

    path_map = _list_top_level_artifacts(run_id)

    downloads = {
        "errors_fuzz": (ARTIFACT_FILES["errors_fuzz"], CSV_DOWNLOAD_TIMEOUT),
        "model_coverage": (ARTIFACT_FILES["model_coverage"], CSV_DOWNLOAD_TIMEOUT),
        "input_coverage": (ARTIFACT_FILES["input_coverage"], CSV_DOWNLOAD_TIMEOUT),
    }

    # Fire off every CSV download at once instead of sequentially - the
    # network I/O overlaps, so total wait time is bounded by the *slowest
    # single* download rather than the sum of all of them.
    local_paths: dict[str, str | None] = {}
    with ThreadPoolExecutor(max_workers=len(downloads)) as ex:
        futures: dict[str, Any] = {}
        for key, (artifact_path, timeout) in downloads.items():
            parent = os.path.dirname(artifact_path)
            if path_map and parent and not _folder_exists(path_map, parent):
                logger.info(
                    "Skipping %-32s run=%s: parent folder not present in artifact listing",
                    artifact_path,
                    _short(run_id),
                )
                local_paths[key] = None
                continue
            futures[key] = ex.submit(download_artifact, run_id, artifact_path, timeout, label=key)

        for key, fut in futures.items():
            try:
                local_paths[key] = fut.result()
            except Exception:
                local_paths[key] = None

    if local_paths.get("errors_fuzz"):
        result["error_df"] = _parse_csv(local_paths["errors_fuzz"])
    if local_paths.get("model_coverage"):
        result["model_coverage_df"] = _parse_csv(local_paths["model_coverage"])
    if local_paths.get("input_coverage"):
        result["input_coverage_df"] = _parse_csv(local_paths["input_coverage"])

    # Existence-only check (no download) for the profiler output - it can be
    # large and most users never open the Profiling tab, so eagerly
    # downloading it here used to be one of the biggest contributors to a
    # slow "Load data" click.
    profile_parent = os.path.dirname(ARTIFACT_FILES["profile"])
    if path_map and _folder_exists(path_map, profile_parent):
        result["has_profile"] = check_artifact_exists(run_id, ARTIFACT_FILES["profile"])

    # Check SHAP folder existence (already known from the top-level listing,
    # no extra network call).
    result["shap_values_in_mlflow"] = _folder_exists(path_map, ARTIFACT_FOLDERS["shap"])

    # Process mutations from error data
    if result["error_df"] is not None:
        has_types, types_list = _process_mutations(result["error_df"])
        result["has_mutation_types"] = has_types
        result["mutation_types"] = types_list

    logger.info(
        "get_run_data_cached(run=%s) finished in %.2fs total",
        _short(run_id),
        time.perf_counter() - overall_start,
    )
    return result
