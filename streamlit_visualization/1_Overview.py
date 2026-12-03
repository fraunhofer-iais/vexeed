# ============================================================================
# File: streamlit_visualization/1_Overview.py
# ============================================================================

"""Streamlit overview page for fuzzing campaign run selection and artifact inspection."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import datetime
import json
import logging
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FutTimeout
from dataclasses import dataclass
from typing import Any

import mlflow
import pandas as pd
import streamlit as st
import yaml
from mlflow.entities import ViewType
from mlflow.tracking.client import MlflowClient

from streamlit_visualization.shared_state import (
    check_artifact_exists,
    download_artifact,
    get_global_store,
    get_run_data_cached,
    set_current_run,
)

st.set_page_config(page_title="Overview Fuzzing Campaign", layout="wide")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

# ------------------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------------------
logger = logging.getLogger("streamlit_visualization.overview")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S")
    )
    logger.addHandler(_handler)
    logger.propagate = False


def _short(run_id: str) -> str:
    """Return the first 8 characters of a run ID for log messages."""
    return (run_id or "")[:8]


# Run discovery must not stay stale for the lifetime of the Streamlit process.
# The sidebar also exposes an explicit refresh action for runs that finish while
# the page is already open.
CACHE_TTL_RUNS = 30
CACHE_TTL_METRICS = 3000
CACHE_TTL_ARTIFACT_INDEX = 3000

# Bounded-download timeouts. Every MLflow artifact download below goes
# through `shared_state.download_artifact`, which reuses one cached
# `ArtifactRepository` per run instead of re-resolving it on every call, and
# logs how long each transfer actually took.
CONFIG_DOWNLOAD_TIMEOUT = 15.0
FAILED_MUTATIONS_DOWNLOAD_TIMEOUT = 30.0
PROFILE_DOWNLOAD_TIMEOUT = 60.0
METRIC_HISTORY_TIMEOUT = 10.0

# Bounded timeouts for the two network calls that block the very FIRST paint
# of this page (populating the run selector): resolving experiment names and
# searching for runs. These used to be completely unbounded, so a slow or
# unreachable tracking server made the app feel like it was frozen on
# startup with no indication of why.
EXPERIMENT_LIST_TIMEOUT = 15.0
RUN_LIST_TIMEOUT = 25.0

# Safety cap: how many failure records get parsed into memory / shown in the UI.
# The complete, uncapped file is always available via the download button, so
# no data is ever lost - this only protects the UI from having to render an
# unbounded number of rows.
MAX_FAILED_MUTATIONS_TO_LOAD = 5000

# Markers after which the "reason" string contains dynamic, per-record content
# (an echoed LLM sentence, a raw LLM response, ...). Only used as a LEGACY
# fallback for failure records written before mutations started recording a
# stable "error_type" field directly (see Mutation.register_failed_mutation).
# New records carry "error_type" and should be grouped on that field instead.
_REASON_DYNAMIC_MARKERS = ["Received:", "Original (from LLM):"]
_REASON_MAX_LEN = 120

# Candidate metric names probed to derive the actual iteration count. Probed
# CONCURRENTLY instead of one-by-one (each is a separate network round trip).
METRIC_HISTORY_CANDIDATES = [
    "oracle_1_values",
    "nr_div_resource_in_pool",
    "max_prob_in_seedpool",
]

ARTIFACT_FILES = {
    "errors": "defectcorpus/defectcorpus.csv",
    "model_coverage": "coverage/coverage.csv",
    "input_coverage": "input_space_coverage/input_space_coverage.csv",
    "profile": "time/results.prof",
    # JSON Lines file - one full-detail failure record per line. Written by
    # MLFlowLogger.store_mutation_error / Mutation.register_failed_mutation.
    "failed_mutations": "mutation_errors/mutation_errors.json",
}

SS = {
    "selected_run_id": "selected_run_id",
    "loaded_run_id": "loaded_run_id",
    "run_data_store": "run_data_store",
    "tracking_uri": "tracking_uri",
    "snakeviz_process": "snakeviz_process",
    "error_df": "error_df",
    "model_coverage_df": "model_coverage_df",
    "input_coverage_df": "input_coverage_df",
    "has_mutation_types": "has_mutation_types",
    "mutation_types": "mutation_types",
    "experiment_filter": "experiment_filter",
    "run_list_refresh": "run_list_refresh",
}

EXPERIMENT_TYPE_ALL = "All"
EXPERIMENT_TYPE_FUZZING = "Fuzzing"
EXPERIMENT_TYPE_BESTN = "BestOfNJailbreaking"


@dataclass
class RunData:
    """Data and metadata of a single MLflow run shown on the overview page."""

    run_id: str
    local_paths: dict[str, str]
    error_df: pd.DataFrame | None
    model_coverage_df: pd.DataFrame | None
    input_coverage_df: pd.DataFrame | None
    has_profile: bool
    metrics: dict[str, float | int | str]
    run_name: str
    experiment_name: str = ""
    config: dict[str, Any] | None = None
    run_info: dict[str, Any] | None = None
    # Cheap existence flag (metadata listing only) - always populated eagerly
    # so the availability badge is accurate without ever downloading the log.
    has_failed_mutations_artifact: bool = False
    # Lazily populated (via the "Load failed mutations log" button in
    # render_failed_mutations) since this file can be large.
    failed_mutations: list[dict[str, Any]] | None = None
    failed_mutations_path: str | None = None
    failed_mutations_capped: bool = False


def _detect_campaign_type(config: dict[str, Any] | None) -> str:
    """Detect whether a config belongs to a Fuzzing or BestOfN campaign."""
    if config is None:
        return "unknown"
    if "n" in config and "k" in config and "seed_pool" not in config:
        return "best_of_n"
    if "seed_pool" in config or "seed_selection_strategy" in config:
        return "fuzzing"
    return "unknown"


# ------------------------------------------------------------------------------
# MLflow helpers
# ------------------------------------------------------------------------------
def init_mlflow(tracking_uri: str | None = None) -> None:
    """Set the MLflow tracking URI and store it in the session state.

    Args:
        tracking_uri (str | None): Explicit URI; falls back to ``MLFLOW_TRACKING_URI``
            (set by docker-compose), then to ``fuzz-mlflow-<user>``, the per-user
            MLflow container used on multi-user hosts.
    """
    try:
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        else:
            env_uri = os.getenv("MLFLOW_TRACKING_URI")
            if env_uri:
                mlflow.set_tracking_uri(env_uri)
            else:
                username = os.getenv("USERNAME") or os.getenv("USER")
                if username:
                    mlflow.set_tracking_uri(f"http://fuzz-mlflow-{username}:5005/")
        uri = mlflow.get_tracking_uri()
        st.session_state[SS["tracking_uri"]] = uri
        try:
            get_global_store()["tracking_uri"] = uri
        except Exception:
            pass
    except Exception as e:
        st.warning(f"Could not set MLflow tracking URI. Error: {e}")


def reset_dashboard() -> None:
    """Clear Streamlit caches and dashboard state before rebuilding the page."""
    # Clear every Streamlit cache, including run data, metrics, artifact
    # indexes, and the global store shared by the dashboard pages.
    st.cache_data.clear()
    st.cache_resource.clear()

    # In particular, remove selected_run_id and loaded_run_id so the selectbox
    # starts with no run selected after the reset.
    st.session_state.clear()


@st.cache_data(show_spinner=False, ttl=CACHE_TTL_RUNS)
def get_experiment_name_map(refresh_token: int = 0) -> dict[str, str]:
    """
    Resolve ``experiment_id -> experiment_name`` for all known experiments.

    Bounded by ``EXPERIMENT_LIST_TIMEOUT`` and timed/logged: this - together
    with ``list_runs_all_experiments`` below, which depends on its result -
    is one of the two network calls that block the very first paint of the
    Overview page, so making it impossible to hang forever (and visible in
    the logs how long it actually took) directly improves perceived startup
    speed.
    """
    t0 = time.perf_counter()
    client = MlflowClient()
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(client.search_experiments, view_type=ViewType.ALL, max_results=100)
        experiments = fut.result(timeout=EXPERIMENT_LIST_TIMEOUT)
    except FutTimeout:
        logger.warning(
            "get_experiment_name_map: TIMED OUT after %.1fs waiting on the MLflow tracking server",
            EXPERIMENT_LIST_TIMEOUT,
        )
        return {}
    except Exception as e:
        logger.warning("get_experiment_name_map: failed (%s)", e)
        return {}
    finally:
        ex.shutdown(wait=False)

    result = {str(e.experiment_id): e.name for e in experiments}
    logger.info(
        "get_experiment_name_map: resolved %d experiment(s) in %.2fs",
        len(result),
        time.perf_counter() - t0,
    )
    return result


@st.cache_data(show_spinner=False, ttl=CACHE_TTL_RUNS)
def list_runs_all_experiments(max_results: int, refresh_token: int = 0) -> pd.DataFrame:
    """
    Fetch the most recent runs across all known experiments.

    Bounded by ``RUN_LIST_TIMEOUT`` and timed/logged for the same reason as
    ``get_experiment_name_map``: this call previously had no timeout at all
    and ran before any UI element was rendered, so a slow/unreachable
    tracking server made the whole app feel frozen on first load with no
    diagnostic information.
    """
    exp_ids = list(get_experiment_name_map(refresh_token).keys()) or ["0"]
    t0 = time.perf_counter()
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(mlflow.search_runs, experiment_ids=exp_ids, max_results=max_results)
        df = fut.result(timeout=RUN_LIST_TIMEOUT)
    except FutTimeout:
        logger.warning("list_runs_all_experiments: TIMED OUT after %.1fs", RUN_LIST_TIMEOUT)
        st.error("Timed out while loading the run list from MLflow. Please retry shortly.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Failed to load runs across experiments. Error: {e}")
        return pd.DataFrame()
    finally:
        ex.shutdown(wait=False)

    if "start_time" in df.columns:
        df = df.sort_values("start_time", ascending=False)
    logger.info(
        "list_runs_all_experiments: loaded %d run(s) across %d experiment(s) in %.2fs",
        len(df),
        len(exp_ids),
        time.perf_counter() - t0,
    )
    return df


@st.cache_data(show_spinner=False, ttl=CACHE_TTL_METRICS)
def collect_run_metrics(run_id: str) -> dict[str, float | int | str]:
    """Collect the error-candidate count and coverage metrics of a run.

    Args:
        run_id (str): MLflow run ID.

    Returns:
        dict[str, float | int | str]: Metric name to value (empty on failure).
    """
    try:
        run = mlflow.get_run(run_id)
        m = dict(run.data.metrics or {})
        out: dict[str, float | int | str] = {
            st.session_state["error_variable_name"]: m.get("nr_error_candidates_found", None)
        }
        for key, val in m.items():
            if "coverage" in key.lower():
                out[key] = val
        return out
    except Exception as e:
        st.error(f"Failed to retrieve metrics for run {run_id}. Error: {e}")
        return {}


@st.cache_data(show_spinner=False, ttl=CACHE_TTL_METRICS)
def get_run_info(run_id: str) -> dict[str, Any]:
    """Fetch basic run metadata plus the actual iteration count.

    The iteration count is derived by probing a handful of candidate metric
    names for their history. Those probes run CONCURRENTLY (bounded by
    ``METRIC_HISTORY_TIMEOUT``) instead of one after another, since each is a
    separate network round trip to the MLflow tracking server.
    """
    try:
        client = MlflowClient()
        run = client.get_run(run_id)
        info = run.info
        start_time = (
            datetime.datetime.fromtimestamp(info.start_time / 1000) if info.start_time else None
        )
        end_time = datetime.datetime.fromtimestamp(info.end_time / 1000) if info.end_time else None
        duration_str = None
        if start_time and end_time:
            total_seconds = int((end_time - start_time).total_seconds())
            h, rem = divmod(total_seconds, 3600)
            m, s = divmod(rem, 60)
            duration_str = f"{h}h {m}m {s}s" if h else (f"{m}m {s}s" if m else f"{s}s")

        actual_iterations = None
        histories: dict[str, Any] = {}

        t0 = time.perf_counter()
        ex = ThreadPoolExecutor(max_workers=len(METRIC_HISTORY_CANDIDATES))
        try:
            futures = {
                ex.submit(client.get_metric_history, run_id, m): m
                for m in METRIC_HISTORY_CANDIDATES
            }
            try:
                for fut in as_completed(futures, timeout=METRIC_HISTORY_TIMEOUT):
                    metric_name = futures[fut]
                    try:
                        histories[metric_name] = fut.result()
                    except Exception:
                        histories[metric_name] = None
            except FutTimeout:
                # Keep whatever completed before the overall timeout expired.
                pass
        finally:
            ex.shutdown(wait=False)
        logger.info(
            "get_run_info(run=%s): metric-history probes took %.2fs",
            _short(run_id),
            time.perf_counter() - t0,
        )

        for metric_name in METRIC_HISTORY_CANDIDATES:
            history = histories.get(metric_name)
            if history:
                actual_iterations = max(h.step for h in history) + 1
                break

        return {
            "start_time": start_time,
            "end_time": end_time,
            "duration_str": duration_str,
            "status": info.status,
            "metrics": dict(run.data.metrics or {}),
            "actual_iterations": actual_iterations,
        }
    except Exception:
        return {}


@st.cache_data(show_spinner=False, ttl=CACHE_TTL_METRICS)
def load_run_config(run_id: str) -> dict[str, Any] | None:
    """Download and parse a run's ``configuration/config.yml``.

    Goes through the shared, bounded, repository-caching
    ``shared_state.download_artifact`` helper instead of a raw
    ``mlflow.artifacts.download_artifacts(run_id=...)`` call - this both
    bounds the download (it previously had NO timeout at all) and avoids
    re-resolving the run's artifact repository from scratch.
    """
    config_dir = download_artifact(
        run_id, "configuration", CONFIG_DOWNLOAD_TIMEOUT, label="configuration"
    )
    if not config_dir:
        return None

    for ext in ("config.yml", "config.yaml"):
        p = os.path.join(config_dir, ext)
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return yaml.safe_load(f)
            except Exception as e:
                logger.warning("Failed to parse %s for run=%s: %s", ext, _short(run_id), e)
                return None
    return None


def _g(d, *keys, default=None):
    """Safely navigate nested dicts/lists."""
    cur = d
    for k in keys:
        if isinstance(cur, dict):
            cur = cur.get(k, default)
        elif isinstance(cur, list) and isinstance(k, int) and k < len(cur):
            cur = cur[k]
        else:
            return default
        if cur is None:
            return default
    return cur


# ------------------------------------------------------------------------------
# Artifact helpers
# ------------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=CACHE_TTL_ARTIFACT_INDEX)
def list_artifacts_recursive(run_id: str) -> set[str]:
    """List all artifact paths of a run (breadth-first).

    Args:
        run_id (str): MLflow run ID.

    Returns:
        set[str]: All artifact paths (empty on failure).
    """
    try:
        client = MlflowClient()
        found: set[str] = set()
        queue: list[str] = [""]
        while queue:
            base = queue.pop(0)
            try:
                infos = client.list_artifacts(run_id, base if base else None)
            except Exception:
                continue
            for info in infos:
                found.add(info.path)
                if getattr(info, "is_dir", False):
                    queue.append(info.path)
        return found
    except Exception:
        return set()


def artifact_exists(run_id: str, artifact_path: str) -> bool:
    """Check whether an artifact file or directory exists in a run.

    Args:
        run_id (str): MLflow run ID.
        artifact_path (str): Path relative to the run's artifact root.

    Returns:
        bool: True if the path or a child of it exists.
    """
    paths = list_artifacts_recursive(run_id)
    ap = artifact_path.rstrip("/")
    return any(p == ap or p.startswith(f"{ap}/") for p in paths)


# ------------------------------------------------------------------------------
# Profiling
# ------------------------------------------------------------------------------
def run_snakeviz(local_profile_path: str) -> None:
    """Start SnakeViz for a profile file, replacing any running instance.

    Args:
        local_profile_path (str): Local path to the ``.prof`` file.
    """
    if not local_profile_path:
        st.error("No profile path available.")
        return
    if shutil.which("snakeviz") is None:
        st.error("SnakeViz is not installed or not in PATH.")
        return
    terminate_snakeviz()
    try:
        st.session_state[SS["snakeviz_process"]] = subprocess.Popen(
            ["snakeviz", local_profile_path]
        )
        st.success("SnakeViz started.")
    except Exception as e:
        st.error(f"Failed to start SnakeViz: {e}")


def terminate_snakeviz() -> None:
    """Kill the running SnakeViz process, if any."""
    proc = st.session_state.get(SS["snakeviz_process"])
    if proc is not None:
        try:
            proc.kill()
        except Exception:
            pass
    st.session_state[SS["snakeviz_process"]] = None


def _ensure_profile_downloaded(run_data: "RunData") -> str | None:
    """Download the profiler artifact on demand, caching the result on ``run_data``.

    ``get_run_data_cached`` only checks whether ``time/results.prof`` exists
    (a cheap listing call); the actual (potentially large) file is only
    transferred here, when the user explicitly asks to inspect profiling
    data, so a plain "Load data" click never has to pay for it.

    Args:
        run_data: The RunData instance for the currently loaded run. Mutated
            in place to cache the downloaded path across reruns.

    Returns:
        Local path to the downloaded ``.prof`` file, or None on failure.
    """
    cached = run_data.local_paths.get(ARTIFACT_FILES["profile"])
    if cached and os.path.isfile(cached):
        return cached

    local_path = download_artifact(
        run_data.run_id, ARTIFACT_FILES["profile"], PROFILE_DOWNLOAD_TIMEOUT, label="results.prof"
    )
    if local_path:
        run_data.local_paths[ARTIFACT_FILES["profile"]] = local_path
    return local_path


# ------------------------------------------------------------------------------
# Prepare run data
# ------------------------------------------------------------------------------
def _load_failed_mutations(run_id: str) -> tuple[list[dict[str, Any]] | None, str | None, bool]:
    """Downloads the JSON-Lines mutation-failure log for a run.

    Called lazily (via the "Load failed mutations log" button in
    ``render_failed_mutations``), not eagerly on every "Load data" click,
    since this file can be large. The download itself goes through the
    shared, bounded, repository-caching ``download_artifact`` helper.

    Parsing is capped at ``MAX_FAILED_MUTATIONS_TO_LOAD`` records so the UI never
    has to hold an unbounded number of (potentially large, free-text-heavy)
    records in memory. The full, uncapped local file path is always returned
    too, so the complete data stays available via a download button regardless
    of the cap.

    Args:
        run_id: The MLflow run ID.

    Returns:
        A tuple ``(records, local_file_path, capped)`` where ``records`` is a
        list of failure-record dicts (or None if none were found/available),
        ``local_file_path`` points at the full downloaded file (or None), and
        ``capped`` indicates whether more records exist in the file than were
        parsed into ``records``.
    """
    fm_path = download_artifact(
        run_id,
        ARTIFACT_FILES["failed_mutations"],
        FAILED_MUTATIONS_DOWNLOAD_TIMEOUT,
        label="mutation_errors.json",
    )
    if not fm_path or not os.path.isfile(fm_path):
        return None, None, False

    records: list[dict[str, Any]] = []
    capped = False
    with open(fm_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if len(records) >= MAX_FAILED_MUTATIONS_TO_LOAD:
                capped = True
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not records:
        return None, fm_path, False
    return records, fm_path, capped


def _resolve_experiment_name(run_id: str) -> str:
    """Resolve the human-readable experiment name for a run (best-effort)."""
    try:
        exp_id = mlflow.get_run(run_id).info.experiment_id
        return get_experiment_name_map().get(str(exp_id), "")
    except Exception:
        return ""


def prepare_run_data(run_id: str, run_name: str, metrics: dict) -> RunData | None:
    """Assemble the ``RunData`` of a run, fetching its metadata concurrently.

    Args:
        run_id (str): MLflow run ID.
        run_name (str): Display name of the run.
        metrics (dict): Pre-collected run metrics.

    Returns:
        RunData | None: The run data, or None if the run data cache fails.
    """
    try:
        shared = get_run_data_cached(run_id)
    except Exception as e:
        st.error(f"Failed to access run data cache: {e}")
        return None

    # Config download, run-info (incl. metric-history probes), the cheap
    # failed-mutations *existence* check, and the experiment-name lookup are
    # all independent MLflow round trips - run them concurrently instead of
    # one after another. Note the (potentially large) failed-mutations LOG
    # ITSELF and the profiler output are intentionally NOT fetched here; see
    # `_load_failed_mutations` / `_ensure_profile_downloaded` for their lazy,
    # on-demand equivalents.
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_config = ex.submit(load_run_config, run_id)
        fut_info = ex.submit(get_run_info, run_id)
        fut_has_fm = ex.submit(check_artifact_exists, run_id, ARTIFACT_FILES["failed_mutations"])
        fut_exp = ex.submit(_resolve_experiment_name, run_id)

        config = fut_config.result()
        run_info = fut_info.result()
        has_failed_mutations_artifact = fut_has_fm.result()
        experiment_name = fut_exp.result()
    logger.info(
        "prepare_run_data(run=%s): metadata fetch (config/run-info/exp-name/"
        "failed-mutations-existence) took %.2fs",
        _short(run_id),
        time.perf_counter() - t0,
    )

    return RunData(
        run_id=run_id,
        local_paths={},
        error_df=shared.get("error_df"),
        model_coverage_df=shared.get("model_coverage_df"),
        input_coverage_df=shared.get("input_coverage_df"),
        has_profile=bool(shared.get("has_profile", False)),
        metrics=metrics,
        run_name=run_name,
        experiment_name=experiment_name,
        config=config,
        run_info=run_info,
        has_failed_mutations_artifact=has_failed_mutations_artifact,
    )


# ------------------------------------------------------------------------------
# Custom CSS
# ------------------------------------------------------------------------------
def inject_custom_css():
    """Inject the custom CSS of the overview page."""
    st.markdown(
        """
    <style>
    /* ---------------------------------------------------------------- */
    /* Global: every flex/grid child below must be allowed to shrink    */
    /* below its content's natural width, otherwise flex/grid wrapping  */
    /* never kicks in and siblings start overlapping on narrow widths.  */
    /* ---------------------------------------------------------------- */
    .run-header,
    .info-bar,
    .info-item,
    .results-grid,
    .result-card,
    .avail-grid,
    .avail-chip,
    .mutation-chip,
    .coverage-chip {
        min-width: 0;
        box-sizing: border-box;
    }

    /* ---- Run header / title ---- */
    .run-header {
        margin-bottom: 0.2rem;
        max-width: 100%;
    }
    .run-title {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.4rem;
        font-size: clamp(1.15rem, 2.2vw, 1.75rem) !important;
        font-weight: 700 !important;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.3 !important;
        overflow-wrap: break-word;
        word-break: break-word;
    }
    .campaign-badge {
        display: inline-block;
        font-size: 1rem;
        font-weight: 600;
        padding: 0.12rem 0.45rem;
        border-radius: 4px;
        margin-left: 0.5rem;
        vertical-align: middle;
        white-space: nowrap;
    }
    .campaign-badge.fuzzing {
        background: rgba(0,150,255,0.12);
        border: 1px solid rgba(0,150,255,0.3);
        color: #64b5f6;
    }
    .campaign-badge.bestofn {
        background: rgba(255,152,0,0.12);
        border: 1px solid rgba(255,152,0,0.3);
        color: #ffb74d;
    }

    /* ---- Info bar (status / started / duration) ---- */
    .info-bar {
        display: flex;
        gap: 1.4rem;
        align-items: flex-start;
        margin: 0.6rem 0 0.8rem 0;
        flex-wrap: wrap;
    }
    .info-item {
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        max-width: 100%;
    }
    .info-label {
        font-size: 0.8rem;
        color: #999;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.1rem;
        white-space: nowrap;
    }
    .info-value {
        font-size: 0.95rem;
        font-weight: 600;
        color: #e0e0e0;
        overflow-wrap: break-word;
        word-break: break-word;
    }
    .info-value.success { color: #00e676; }
    .info-value.fail { color: #ff5252; }
    .info-value.running { color: #ffd740; }

    /* ---- Results grid (result cards) ---- */
    .results-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
        gap: 0.4rem;
        margin: 0.6rem 0;
        width: 100%;
    }
    .result-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 6px;
        padding: 0.45rem 0.6rem;
        overflow: hidden;
    }
    .result-card .rc-label {
        font-size: 0.72rem;
        color: #999;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.1rem;
        overflow-wrap: break-word;
    }
    .result-card .rc-value {
        font-size: clamp(0.85rem, 1.4vw, 1.0rem);
        font-weight: 700;
        color: #fff;
        overflow-wrap: break-word;
    }

    /* ---- Availability chips ---- */
    .avail-section {
        margin: 1rem 0 0.5rem 0;
        max-width: 100%;
    }
    .avail-section .avail-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: #bbb;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.5rem;
    }
    .avail-grid {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .avail-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 6px;
        padding: 0.35rem 0.7rem;
        font-size: 0.8rem;
        color: #ccc;
        white-space: nowrap;
    }
    .avail-chip .chip-icon { font-size: 0.9rem; }
    .avail-chip.available { border-color: rgba(0,230,118,0.3); }
    .avail-chip.unavailable { border-color: rgba(255,82,82,0.2); opacity: 0.6; }

    /* ---- Configuration tables ---- */
    .config-section-title {
        font-size: 0.8rem;
        font-weight: 700;
        color: #aaa;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin: 0.8rem 0 0.4rem 0;
        padding-bottom: 0.2rem;
        border-bottom: 1px solid rgba(255,255,255,0.06);
    }
    .config-table {
        width: 100%;
        max-width: 100%;
        font-size: 0.9rem;
        border-collapse: collapse;
        table-layout: fixed;
    }
    .config-table td {
        padding: 0.25rem 0.4rem;
        border-bottom: 1px solid rgba(255,255,255,0.04);
        overflow-wrap: break-word;
        word-break: break-word;
        vertical-align: top;
    }
    .config-table td:first-child {
        color: #999;
        width: 48%;
    }
    .config-table td:last-child {
        color: #ddd;
        font-family: 'SF Mono', 'Fira Code', monospace;
        font-size: 0.78rem;
    }

    /* ---- Chips (mutations / coverage) ---- */
    .mutation-chip,
    .coverage-chip {
        display: inline-block;
        max-width: 100%;
        overflow-wrap: break-word;
        padding: 0.15rem 0.45rem;
        margin: 0.1rem 0.15rem;
        font-size: 0.75rem;
        border-radius: 4px;
    }
    .mutation-chip {
        background: rgba(124,77,255,0.1);
        border: 1px solid rgba(124,77,255,0.25);
        color: #c9b3ff;
    }
    .mutation-chip.llm {
        background: rgba(255,215,0,0.08);
        border-color: rgba(255,215,0,0.25);
        color: #ffe082;
    }
    .coverage-chip {
        background: rgba(0,210,211,0.08);
        border: 1px solid rgba(0,210,211,0.2);
        color: #80deea;
    }
    .coverage-chip .alias-tag {
        font-weight: 700;
        color: #4dd0e1;
    }

    /* ------------------------------------------------------------------ */
    /* Responsive breakpoints                                            */
    /* ------------------------------------------------------------------ */

    /* Streamlit's own `st.columns()` breakpoint only triggers at a very
       small viewport width - far narrower than where the 3-column
       Configuration layout on this page starts visually colliding.
       Stack columns earlier so their content never has to shrink below
       its natural width. */
    @media (max-width: 992px) {
        div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            row-gap: 1rem;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            width: 100% !important;
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }
    }

    /* On very narrow widths, drop the "45/48% label column" split in
       config tables altogether and stack label/value instead - avoids
       the two cells ever competing for horizontal space. */
    @media (max-width: 480px) {
        .config-table,
        .config-table tbody,
        .config-table tr {
            display: block;
            width: 100%;
        }
        .config-table td {
            display: block;
            width: 100% !important;
        }
        .config-table td:first-child {
            padding-bottom: 0;
            font-size: 0.75rem;
        }
        .config-table td:last-child {
            padding-top: 0.1rem;
        }
        .info-bar {
            gap: 0.9rem;
        }
    }
    </style>
    """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# Render: Page header
# ------------------------------------------------------------------------------
def render_page_header(run_data: RunData) -> None:
    """Render the run title, campaign badge and status bar.

    Args:
        run_data (RunData): Data of the selected run.
    """
    info = getattr(run_data, "run_info", None) or {}
    config = getattr(run_data, "config", None)
    campaign_type = _detect_campaign_type(config)

    badge_html = ""
    if campaign_type == "best_of_n":
        badge_html = '<span class="campaign-badge bestofn">Best-of-N</span>'
    elif campaign_type == "fuzzing":
        badge_html = '<span class="campaign-badge fuzzing">Fuzzing</span>'

    st.markdown(
        f"""<div class="run-header"><p class="run-title">{run_data.run_name}{badge_html}</p></div>""",
        unsafe_allow_html=True,
    )

    # Info bar
    status = info.get("status", "UNKNOWN")
    status_class = (
        "success" if status == "FINISHED" else ("fail" if status == "FAILED" else "running")
    )
    status_icon = {"FINISHED": "✓", "FAILED": "✗", "RUNNING": "⟳"}.get(status, "?")

    start = info.get("start_time")
    start_str = start.strftime("%Y-%m-%d %H:%M") if start else "—"
    duration = info.get("duration_str", "—")

    st.markdown(
        f"""<div class="info-bar">"""
        f"""<div class="info-item"><span class="info-label">Status</span><span class="info-value {status_class}">{status_icon} {status}</span></div>"""
        f"""<div class="info-item"><span class="info-label">Started</span><span class="info-value">{start_str}</span></div>"""
        f"""<div class="info-item"><span class="info-label">Duration</span><span class="info-value">{duration}</span></div>"""
        f"""</div>""",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# Render: Results summary
# ------------------------------------------------------------------------------
def render_results(run_data: RunData) -> None:
    """Render the results summary cards (errors, iterations, coverage, ...).

    Args:
        run_data (RunData): Data of the selected run.
    """
    info = getattr(run_data, "run_info", None) or {}
    config = getattr(run_data, "config", None)
    metrics = info.get("metrics", {})
    campaign_type = _detect_campaign_type(config)

    n_errors = metrics.get("nr_error_candidates_found")
    # This must reflect *actual mutation failures* (e.g. LLM reconstruction
    # failures), which are logged as "failed_mutations_total" by MLFlowLogger.
    n_failed_mutations = metrics.get("failed_mutations_total")

    actual_iters = info.get("actual_iterations")
    iters_str = str(int(actual_iters)) if actual_iters is not None else "—"

    if campaign_type == "best_of_n":
        k = _g(config, "k", default=None)
        n = _g(config, "n", default=None)
        preds_str = str(k) if k is not None else "—"
        preds_label = "Batch Size (k)"
        total_n_str = str(n) if n is not None else None
    else:
        pool_batch_size = _g(config, "seed_pool", "pool_batch_size", default=None)
        nr_batches_per_it = _g(config, "seed_selection_strategy", "nr_batches_per_it", default=None)
        preds_per_it = (
            pool_batch_size * nr_batches_per_it
            if isinstance(pool_batch_size, int) and isinstance(nr_batches_per_it, int)
            else None
        )
        preds_str = str(preds_per_it) if preds_per_it else "—"
        preds_label = "Predictions / Iter"
        total_n_str = None

    # Final coverage
    cov_metrics = {
        k_name: v
        for k_name, v in metrics.items()
        if "coverage" in k_name.lower() and "total" in k_name.lower()
    }
    cov_str = "—"
    cov_label = "Final Coverage"
    for k_name, v in cov_metrics.items():
        if "multisection" in k_name.lower() or "kmult" in k_name.lower():
            cov_str = f"{v:.4f}"
            cov_label = "k-Multisection Cov."
            break
    if cov_str == "—":
        for k_name, v in cov_metrics.items():
            if "neuron" in k_name.lower() or "activation" in k_name.lower():
                cov_str = f"{v:.4f}"
                cov_label = "Neuron Act. Cov."
                break
    if cov_str == "—":
        for k_name, v in cov_metrics.items():
            if "jensen" in k_name.lower() or "shannon" in k_name.lower():
                cov_str = f"{v:.4f}"
                cov_label = "Jensen-Shannon Cov."
                break
    if cov_str == "—" and cov_metrics:
        k_name, v = max(cov_metrics.items(), key=lambda x: x[1])
        cov_str = f"{v:.4f}"

    errors_str = str(int(n_errors)) if n_errors is not None else "—"
    failed_mutations_str = str(int(n_failed_mutations)) if n_failed_mutations is not None else "—"

    # Build all cards as a list of (label, value) tuples
    cards: list[tuple[str, str]] = [
        ("Error Candidates", errors_str),
        ("Iterations", iters_str),
        (cov_label, cov_str),
        (preds_label, preds_str),
    ]
    if campaign_type == "best_of_n" and total_n_str:
        cards.append(("Total Iterations (n)", total_n_str))
    cards.append(("Failed Mutations", failed_mutations_str))

    # Render as single HTML block
    cards_inner = "".join(
        f'<div class="result-card"><div class="rc-label">{label}</div><div class="rc-value">{value}</div></div>'
        for label, value in cards
    )
    st.markdown(
        f'<div class="results-grid">{cards_inner}</div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# Render: Data availability
# ------------------------------------------------------------------------------
def render_data_availability(run_data: RunData) -> None:
    """Render chips showing which artifacts are available for the run.

    Args:
        run_data (RunData): Data of the selected run.
    """
    config = getattr(run_data, "config", None)

    items = [
        ("📋", "Defectcorpus", run_data.error_df is not None),
        ("📈", "Coverage", run_data.model_coverage_df is not None),
        ("🔬", "Profiling", run_data.has_profile),
        ("📊", "Analytics", bool(_g(config, "analytics"))),
        # Cheap existence flag (no download performed yet) - defensive
        # getattr guards against RunData instances cached in st.session_state
        # before this field existed (e.g. across a Streamlit hot-reload).
        ("⚠️", "Failed Mutations", bool(getattr(run_data, "has_failed_mutations_artifact", False))),
    ]

    chips_html = "".join(
        f'<span class="avail-chip {"available" if av else "unavailable"}"><span class="chip-icon">{icon}</span>{label} {"✅" if av else "❌"}</span>'
        for icon, label, av in items
    )

    st.markdown(
        f'<div class="avail-section"><div class="avail-title">Available Artifacts</div><div class="avail-grid">{chips_html}</div></div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# Render: Failed mutations
# ------------------------------------------------------------------------------
def _normalize_error_type(reason: str | None) -> str:
    """Legacy fallback: normalizes a raw ``reason`` string into a groupable label.

    Several ``reason`` values embed dynamic, per-record content after a fixed
    lead-in (e.g. an echoed LLM sentence, or the full raw LLM response). Left
    as-is, these would fragment what is really the *same* underlying error
    (e.g. "could not locate the sentence in the text") into many distinct
    groups. This trims off everything from the first known dynamic marker
    onwards, and otherwise caps the length as a fallback so still-unbounded
    dynamic text (e.g. from a rule-based augmenter's raw exception message)
    can't blow up the number of distinct groups either.

    Only used for failure records that predate the explicit ``error_type``
    field (see ``_get_error_type``); new records always carry their own
    stable ``error_type`` and don't need this heuristic.

    Args:
        reason: The raw ``reason`` field from a failure record.

    Returns:
        A normalized, groupable error-type label.
    """
    if not reason:
        return "Unknown"
    normalized = reason.strip()
    for marker in _REASON_DYNAMIC_MARKERS:
        idx = normalized.find(marker)
        if idx != -1:
            normalized = normalized[: idx + len(marker)].strip()
            break
    if len(normalized) > _REASON_MAX_LEN:
        normalized = normalized[:_REASON_MAX_LEN].rstrip() + "…"
    return normalized


def _get_error_type(rec: dict[str, Any]) -> str:
    """Returns the stable, groupable error-type label for a failure record.

    Prefers the explicit ``error_type`` field written by the mutation itself
    (e.g. ``"reconstruction_failed"``, ``"timeout"``, ``"empty_mutated_sentence"``),
    which stays identical across records that failed for the same underlying
    reason even though ``reason`` may embed different per-record free text
    (echoed sentences, full original text, ...). Falls back to normalizing
    ``reason`` for older records logged before ``error_type`` existed.

    Args:
        rec: A single failure record as loaded from ``mutation_errors.json``.

    Returns:
        str: The record's error-type label.
    """
    error_type = rec.get("error_type")
    if error_type:
        return str(error_type)
    return _normalize_error_type(rec.get("reason"))


def render_failed_mutations(run_data: RunData) -> None:
    """Renders recorded mutation failures grouped/filtered by *error type*,
    not by mutation/model identifier: a totals-by-error-type table plus a
    single-record inspector (with its own error-type filter and text search).

    Backed by ``mutation_errors/mutation_errors.json`` (JSON Lines), written
    immediately whenever a mutation fails (``Mutation.register_failed_mutation``
    / ``MLFlowLogger.store_mutation_error``). Each record includes a stable
    ``error_type`` field (e.g. ``"reconstruction_failed"``, ``"timeout"``) plus
    a full-detail ``reason`` string, the mutation's full configured settings,
    the complete original text, and - for LLM mutations - the complete prompt,
    raw LLM response, and the exact original/mutated sentences the LLM echoed
    back. ``error_type`` stays identical across records that failed for the
    same underlying cause even though ``reason`` differs per seed, so it -
    not ``reason`` - is what grouping/filtering here is based on.

    The log itself is only fetched lazily (via a button below), not eagerly
    on "Load data", since it can be large; the file's mere *existence* is
    already known cheaply via ``has_failed_mutations_artifact``.

    All access to ``RunData`` fields introduced alongside this feature goes
    through ``getattr(..., default)``: session-state-cached ``RunData``
    instances created before these fields existed (e.g. across a Streamlit
    hot-reload) would otherwise raise ``AttributeError``.
    """
    if not getattr(run_data, "has_failed_mutations_artifact", False):
        st.info("No failed mutations recorded for this run.")
        return

    records = getattr(run_data, "failed_mutations", None)
    if records is None:
        st.caption(
            "A failed-mutations log was recorded for this run. It is not downloaded "
            "automatically (it can be large) - click below to fetch and inspect it."
        )
        if st.button("📥 Load failed mutations log", key=f"load_failed_mut_{run_data.run_id}"):
            with st.spinner("Downloading & parsing failed-mutations log…"):
                loaded_records, path, capped = _load_failed_mutations(run_data.run_id)
            # Mutate the cached RunData instance in place so the loaded data
            # persists across reruns without re-downloading.
            run_data.failed_mutations = loaded_records
            run_data.failed_mutations_path = path
            run_data.failed_mutations_capped = capped
            if loaded_records is None:
                st.warning("The log could not be loaded (see server logs for details).")
            st.rerun()
        return

    failed_mutations_path = getattr(run_data, "failed_mutations_path", None)
    failed_mutations_capped = getattr(run_data, "failed_mutations_capped", False)

    n_loaded = len(records)
    st.caption(
        f"{n_loaded}{'+' if failed_mutations_capped else ''} failed mutation(s) "
        "recorded across the run."
    )
    if failed_mutations_capped:
        st.warning(
            f"Only the first {MAX_FAILED_MUTATIONS_TO_LOAD} records were loaded into this view "
            "for performance. Download the full raw log below to inspect everything."
        )

    if failed_mutations_path and os.path.isfile(failed_mutations_path):
        with open(failed_mutations_path, "rb") as f:
            st.download_button(
                "⬇️ Download full raw log (JSON Lines)",
                data=f.read(),
                file_name="mutation_errors.json",
                mime="application/json",
                key=f"dl_mutation_errors_{run_data.run_id}",
            )

    # Stable error type per record (see `_get_error_type`), computed once and
    # reused for both the summary table and the inspection filter below.
    error_types = [_get_error_type(rec) for rec in records]

    # ---- Table: number of failures per error type (all loaded records) ----
    counts: dict[str, int] = {}
    for et in error_types:
        counts[et] = counts.get(et, 0) + 1
    summary_df = pd.DataFrame(
        sorted(counts.items(), key=lambda kv: kv[1], reverse=True),
        columns=["Error Type", "Failures"],
    )
    st.dataframe(summary_df, width="stretch", hide_index=True)

    # ---- Inspection: filter by error type + search, then view one full record ----
    st.markdown("#### Inspect a single record")
    error_type_options = sorted(counts.keys())
    col_filter, col_search = st.columns([1, 2])
    with col_filter:
        selected_error_types = st.multiselect(
            "Filter by error type",
            options=error_type_options,
            default=[],
            key=f"failed_mut_filter_{run_data.run_id}",
        )
    with col_search:
        search_term = st.text_input(
            "Search reason / text (case-insensitive)",
            value="",
            key=f"failed_mut_search_{run_data.run_id}",
        )

    def _matches(i: int, rec: dict[str, Any]) -> bool:
        if selected_error_types and error_types[i] not in selected_error_types:
            return False
        if search_term:
            haystack = " ".join(
                str(rec.get(k, ""))
                for k in (
                    "error_type",
                    "reason",
                    "text",
                    "original_text",
                    "llm_prompt",
                    "llm_raw_response",
                    "llm_original_sentence",
                    "llm_mutated_sentence",
                )
            ).lower()
            if search_term.lower() not in haystack:
                return False
        return True

    filtered_indices = [i for i, rec in enumerate(records) if _matches(i, rec)]
    st.caption(f"{len(filtered_indices)} record(s) match the current filter.")
    if not filtered_indices:
        return

    selected_row = st.selectbox(
        "Select record # to inspect",
        options=filtered_indices,
        format_func=lambda i: f"#{i} — {error_types[i]}",
        key=f"failed_mut_inspect_{run_data.run_id}",
    )
    if selected_row is not None:
        st.json(records[selected_row])


# ------------------------------------------------------------------------------
# Render: Configuration
# ------------------------------------------------------------------------------
def _config_table(rows: list[tuple[str, str]]) -> str:
    """Build an HTML table from ``(label, value)`` rows."""
    trs = "".join(f"<tr><td>{label}</td><td>{value}</td></tr>" for label, value in rows)
    return f'<table class="config-table">{trs}</table>'


def render_configuration(run_data: RunData) -> None:
    """Render the run configuration according to its campaign type.

    Args:
        run_data (RunData): Data of the selected run.
    """
    config = getattr(run_data, "config", None)
    if config is None:
        st.info("No configuration found for this run.")
        return

    campaign_type = _detect_campaign_type(config)

    if campaign_type == "best_of_n":
        _render_configuration_best_of_n(config)
    else:
        _render_configuration_fuzzing(config)


def _render_mutation_chips(mut: dict[str, Any]) -> str:
    """Build HTML chips for a flat list of mutation configs.

    ``mutation_strategy.mutations`` is a flat list of mutation dicts (each with
    its own style/type/weight/model), not a list of groups containing a
    nested "types" list.
    """
    mutations = _g(mut, "mutations", default=[])
    chips_html = ""
    for t in mutations if isinstance(mutations, list) else []:
        style = t.get("style", "?")
        mtype = t.get("type", "?")
        weight = t.get("weight", 1.0)
        model = t.get("model", "")
        cls = "mutation-chip llm" if mtype == "LLM" else "mutation-chip"
        label = style
        if model:
            label += f" ({model})"
        if weight != 1.0:
            label += f" w={weight}"
        chips_html += f'<span class="{cls}">{label}</span>'
    return chips_html


def _render_coverage_chips(config: dict[str, Any]) -> str:
    """Build HTML chips for the configured coverage models."""
    cov_models = _g(config, "coverage_model", default=[])
    chips_html = ""
    for cm in cov_models if isinstance(cov_models, list) else []:
        style = cm.get("style", "?")
        ctype = cm.get("coverage_type", "?")
        alias = cm.get("alias", "")
        params = ""
        if style == "neuron_activation":
            params = f" θ={cm.get('coverage_threshold', '?')}"
        elif style in ("k_multisection", "jensen_shannon"):
            params = f" k={cm.get('k', '?')}"
        alias_html = f' <span class="alias-tag">→{alias}</span>' if alias else ""
        short_style = (
            style.replace("neuron_activation", "NAC")
            .replace("k_multisection", "kMSC")
            .replace("jensen_shannon", "JS")
        )
        chips_html += (
            f'<span class="coverage-chip">{short_style}/{ctype}{params}{alias_html}</span>'
        )
    return chips_html


def _render_configuration_best_of_n(config: dict[str, Any]) -> None:
    """Render configuration for Best-of-N campaigns."""
    col1, col2, col3 = st.columns(3)

    with col1:
        n = _g(config, "n", default="—")
        k = _g(config, "k", default="—")
        random_seed = _g(config, "random_seed", default="—")
        profile_code = _g(config, "profile_code", default=False)
        analytics = _g(config, "analytics", default=False)

        st.markdown(
            '<div class="config-section-title">🎲 Campaign Parameters</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            _config_table(
                [
                    ("Total iterations (n)", str(n)),
                    ("Batch size (k)", str(k)),
                    (
                        "Total evaluations",
                        str(n * k) if isinstance(n, int) and isinstance(k, int) else "—",
                    ),
                    ("Random seed", str(random_seed)),
                    ("Profiling", "✓" if profile_code else "✗"),
                    ("Analytics", "✓" if analytics else "✗"),
                ]
            ),
            unsafe_allow_html=True,
        )

        # Model
        model_name = _g(config, "model", "name", default="—")
        model_domain = _g(config, "model", "domain", default="—")
        pred_batch = _g(config, "model", "prediction_parameters", "batch_size", default="—")

        st.markdown('<div class="config-section-title">🤖 Model</div>', unsafe_allow_html=True)
        st.markdown(
            _config_table(
                [
                    ("Name", str(model_name)),
                    ("Domain", str(model_domain)),
                    ("Prediction batch", str(pred_batch)),
                ]
            ),
            unsafe_allow_html=True,
        )

    with col2:
        # Coverage
        st.markdown(
            '<div class="config-section-title">📏 Coverage Models</div>', unsafe_allow_html=True
        )
        chips_html = _render_coverage_chips(config)
        if chips_html:
            st.markdown(chips_html, unsafe_allow_html=True)
        else:
            st.caption("None configured")

    with col3:
        # Mutations
        st.markdown('<div class="config-section-title">🧬 Mutations</div>', unsafe_allow_html=True)
        mut = _g(config, "mutation_strategy", default={})
        parallel = _g(mut, "parallelize", default=False)

        if parallel:
            st.markdown(
                '<div style="font-size:0.75rem;color:#999;margin-bottom:0.4rem;">⚡ parallel</div>',
                unsafe_allow_html=True,
            )

        chips_html = _render_mutation_chips(mut)
        if chips_html:
            st.markdown(chips_html, unsafe_allow_html=True)
        else:
            st.caption("None configured")

        # Logging
        st.markdown('<div class="config-section-title">📝 Logging</div>', unsafe_allow_html=True)
        log_spec = _g(config, "logging", default={})
        console_level = _g(log_spec, "console_level", default="—")
        st.markdown(
            _config_table([("Console level", str(console_level))]),
            unsafe_allow_html=True,
        )


def _render_configuration_fuzzing(config: dict[str, Any]) -> None:
    """Render configuration for Fuzzing campaigns."""
    col1, col2, col3 = st.columns(3)

    with col1:
        # Seed Pool
        pool = _g(config, "seed_pool", default={})
        initial_pool = _g(pool, "initial_pool_size", default="—")
        max_pool = _g(pool, "max_pool_size", default="—")
        batch_sz = _g(pool, "pool_batch_size", default="—")
        history = _g(pool, "history_depth", default="—")
        nr_removal = _g(pool, "nr_considered_for_removal", default="—")
        n_slots = (
            max_pool // batch_sz
            if isinstance(max_pool, int) and isinstance(batch_sz, int) and batch_sz > 0
            else "—"
        )

        seed_init = _g(pool, "seed_initialization", default={})
        method_type = _g(seed_init, "method", "type", default="—")

        st.markdown('<div class="config-section-title">🏊 Seed Pool</div>', unsafe_allow_html=True)
        st.markdown(
            _config_table(
                [
                    ("Initial → max seed capacity", f"{initial_pool} → {max_pool}"),
                    ("Batch size × nr of batches(slots)", f"{batch_sz} × {n_slots}"),
                    ("Seed history depth", str(history)),
                    ("Weak batches eligible for replacement", str(nr_removal)),
                    ("Init method", str(method_type)),
                ]
            ),
            unsafe_allow_html=True,
        )

        # Selection & Fitness
        sel = _g(config, "seed_selection_strategy", default={})
        nr_batches_it = _g(sel, "nr_batches_per_it", default="—")
        ff = _g(config, "fitness_function", default={})
        ff_style = _g(ff, "style", default="—")
        ff_equalize = _g(ff, "step_until_equalized", default="—")
        ff_strategy = _g(ff, "new_batches_ff_strategy", default="—")
        ff_inherit = _g(ff, "inheritance_weight", default="—")
        ff_diversity_weight = _g(ff, "diversity_weight", default="—")
        scaling = _g(ff, "nr_last_batch_for_scaling", default="—")

        st.markdown(
            '<div class="config-section-title">🎯 Selection & Fitness</div>', unsafe_allow_html=True
        )
        st.markdown(
            _config_table(
                [
                    ("Batches / iteration", str(nr_batches_it)),
                    ("Fitness style", str(ff_style)),
                    ("Equalization steps", str(ff_equalize)),
                    ("New batch strategy", str(ff_strategy)),
                    ("Inheritance weight", str(ff_inherit)),
                    ("Diversity weight", str(ff_diversity_weight)),
                    ("Min Max Scaler Window size", str(scaling)),
                ]
            ),
            unsafe_allow_html=True,
        )

    with col2:
        # Model
        model_name = _g(config, "model", "name", default="—")
        pred_batch = _g(config, "model", "prediction_parameters", "batch_size", default="—")
        random_seed = _g(config, "random_seed", default="—")
        profile_code = _g(config, "profile_code", default=False)
        analytics = _g(config, "analytics", default=False)

        st.markdown('<div class="config-section-title">🤖 Model</div>', unsafe_allow_html=True)
        st.markdown(
            _config_table(
                [
                    ("Name", str(model_name)),
                    ("Prediction batch", str(pred_batch)),
                    ("Random seed", str(random_seed)),
                    ("Profiling", "✓" if profile_code else "✗"),
                    ("Analytics", "✓" if analytics else "✗"),
                ]
            ),
            unsafe_allow_html=True,
        )

        # Termination
        st.markdown(
            '<div class="config-section-title">🛑 Termination</div>', unsafe_allow_html=True
        )
        term_criteria = _g(config, "termination_criterion", default=[])
        term_rows = []
        for tc in term_criteria if isinstance(term_criteria, list) else []:
            s = tc.get("style", "")
            if s == "iteration_count_termination":
                term_rows.append(("Max iterations", str(tc.get("max_iterations", "—"))))
            elif s == "runtime_duration_termination":
                term_rows.append(("Max runtime", f"{tc.get('max_runtime_min', '—')} min"))
            elif s == "pool_diversity_termination":
                term_rows.append(("Min diversity", str(tc.get("min_original_seeds_in_pool", "—"))))
            elif s == "over_mutation_termination":
                term_rows.append(("Max muts/seed", str(tc.get("max_mutations_per_seed", "—"))))
        if term_rows:
            st.markdown(_config_table(term_rows), unsafe_allow_html=True)
        else:
            st.caption("None configured")

        # Coverage
        st.markdown(
            '<div class="config-section-title">📏 Coverage Models</div>', unsafe_allow_html=True
        )
        chips_html = _render_coverage_chips(config)
        if chips_html:
            st.markdown(chips_html, unsafe_allow_html=True)
        else:
            st.caption("None configured")

    with col3:
        # Mutations
        st.markdown('<div class="config-section-title">🧬 Mutations</div>', unsafe_allow_html=True)
        mut = _g(config, "mutation_strategy", default={})
        parallel = _g(mut, "parallelize", default=False)

        if parallel:
            st.markdown(
                '<div style="font-size:0.75rem;color:#999;margin-bottom:0.4rem;">⚡ parallel</div>',
                unsafe_allow_html=True,
            )

        chips_html = _render_mutation_chips(mut)
        if chips_html:
            st.markdown(chips_html, unsafe_allow_html=True)
        else:
            st.caption("None configured")

        # Seed Init details
        pool = _g(config, "seed_pool", default={})
        seed_init = _g(pool, "seed_initialization", default={})
        embed_model = _g(seed_init, "embedding", "pretrained_model", default=None)
        dr_type = _g(seed_init, "dimensionality_reduction", "type", default=None)
        dr_dims = _g(seed_init, "dimensionality_reduction", "n_dimensions", default=None)

        if embed_model or dr_type:
            st.markdown(
                '<div class="config-section-title">🌱 Embeddings & DR</div>', unsafe_allow_html=True
            )
            embed_rows = []
            if embed_model:
                embed_rows.append(("Embedding", str(embed_model)))
            if dr_type:
                dr_str = f"{dr_type}" + (f" ({dr_dims}d)" if dr_dims else "")
                embed_rows.append(("Dim. reduction", dr_str))
            st.markdown(_config_table(embed_rows), unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# Cache purge
# ------------------------------------------------------------------------------
def _purge_local_session_on_run_change(prev_run_id: str | None) -> None:
    """Drop cached session data of the previously loaded run."""
    try:
        if prev_run_id:
            st.session_state.get(SS["run_data_store"], {}).pop(prev_run_id, None)
    except Exception:
        pass
    for k in (
        "error_df",
        "model_coverage_df",
        "input_coverage_df",
        "has_mutation_types",
        "mutation_types",
    ):
        try:
            st.session_state.pop(SS.get(k, k), None)
        except Exception:
            pass


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main() -> None:
    """Render the overview page."""
    inject_custom_css()

    # Render a title immediately, before any network calls: the sidebar's run
    # selector can only be populated once `list_runs_all_experiments()`
    # returns, which is a real (bounded, now-logged) network round trip. This
    # gives the browser something to paint right away instead of an entirely
    # blank page while that call is in flight.
    st.title("🚀 Fuzzing Campaign Overview")

    st.session_state.setdefault(SS["snakeviz_process"], None)
    st.session_state.setdefault(SS["run_data_store"], {})
    st.session_state.setdefault(SS["has_mutation_types"], False)
    st.session_state.setdefault(SS["mutation_types"], [])
    st.session_state.setdefault(SS["experiment_filter"], EXPERIMENT_TYPE_ALL)
    st.session_state.setdefault(SS["run_list_refresh"], 0)
    st.session_state["error_variable_name"] = get_global_store().get("error_variable_name")

    g = get_global_store()
    last_loaded = st.session_state.get(SS["loaded_run_id"])
    default_run = last_loaded or g.get("current_run_id")
    st.session_state.setdefault(SS["selected_run_id"], default_run)

    init_mlflow()

    # Clear all cached data and selection state before rebuilding the page.
    with st.sidebar:
        st.header("Setup")
        if st.button("🔄 Clear cache and refresh runs", use_container_width=True):
            reset_dashboard()
            st.rerun()

    page_t0 = time.perf_counter()
    with st.spinner("Loading available runs…"):
        runs_df = list_runs_all_experiments(
            max_results=100,
            refresh_token=st.session_state[SS["run_list_refresh"]],
        )
    logger.info(
        "Overview page: initial run-list fetch took %.2fs (cached for %ds afterwards)",
        time.perf_counter() - page_t0,
        CACHE_TTL_RUNS,
    )

    # --- Sidebar ---
    with st.sidebar:
        # Experiment type filter
        experiment_filter = st.radio(
            "Campaign type",
            options=[EXPERIMENT_TYPE_ALL, EXPERIMENT_TYPE_FUZZING, EXPERIMENT_TYPE_BESTN],
            index=0,
            horizontal=True,
            key=SS["experiment_filter"],
        )

        finished_only = st.checkbox("Finished runs only", value=True)

        df_for_select = runs_df.copy()
        if not df_for_select.empty and "experiment_id" in df_for_select.columns:
            exp_name_map = get_experiment_name_map(st.session_state[SS["run_list_refresh"]])

            if experiment_filter == EXPERIMENT_TYPE_ALL:
                target_names = {"Fuzzing", "BestOfNJailbreaking"}
            elif experiment_filter == EXPERIMENT_TYPE_FUZZING:
                target_names = {"Fuzzing"}
            else:
                target_names = {"BestOfNJailbreaking"}

            matching = [eid for eid, name in exp_name_map.items() if name in target_names]
            if matching:
                df_for_select = df_for_select[df_for_select["experiment_id"].isin(matching)]
            else:
                st.warning(f"No experiments found for: {', '.join(target_names)}")
                df_for_select = pd.DataFrame()

        if finished_only and not df_for_select.empty and "status" in df_for_select.columns:
            df_for_select = df_for_select[
                df_for_select["status"].astype(str).str.upper() == "FINISHED"
            ]

        run_ids: list[str] = df_for_select["run_id"].tolist() if not df_for_select.empty else []
        names_series = df_for_select.get("tags.mlflow.runName", pd.Series([""] * len(run_ids)))
        run_names = names_series.fillna("").astype(str).tolist() if not df_for_select.empty else []

        exp_id_col = df_for_select["experiment_id"].tolist() if not df_for_select.empty else []
        exp_name_map = get_experiment_name_map(st.session_state[SS["run_list_refresh"]])
        id_to_name: dict[str, str] = {}
        for rid, rn, eid in zip(run_ids, run_names, exp_id_col):
            display_name = rn if rn.strip() else rid[:8]
            exp_n = exp_name_map.get(str(eid), "")
            if experiment_filter == EXPERIMENT_TYPE_ALL and exp_n:
                prefix = "🎯" if exp_n == "Fuzzing" else "🎲"
                display_name = f"{prefix} {display_name}"
            id_to_name[rid] = display_name

        for rid in [
            st.session_state.get(SS["selected_run_id"]),
            st.session_state.get(SS["loaded_run_id"]),
        ]:
            if rid and rid not in run_ids:
                run_ids.append(rid)
                id_to_name.setdefault(rid, rid[:8])

        st.selectbox(
            "Run",
            options=[None] + run_ids,
            key=SS["selected_run_id"],
            format_func=lambda rid: (
                "-- Select --" if rid is None else id_to_name.get(rid, str(rid)[:8])
            ),
        )

        can_load = st.session_state[SS["selected_run_id"]] is not None
        load_clicked = st.button("Load data", type="primary", disabled=not can_load)

    # --- Load ---
    if load_clicked and st.session_state[SS["selected_run_id"]]:
        selected_run_id = st.session_state[SS["selected_run_id"]]
        prev_loaded = st.session_state.get(SS["loaded_run_id"])
        if prev_loaded and prev_loaded != selected_run_id:
            _purge_local_session_on_run_change(prev_loaded)
        terminate_snakeviz()

        load_t0 = time.perf_counter()
        with st.spinner("Loading…"):
            metrics = collect_run_metrics(selected_run_id)
            run_name = id_to_name.get(selected_run_id, selected_run_id[:8])
            run_data = prepare_run_data(selected_run_id, str(run_name), metrics)
        logger.info(
            "'Load data' click for run=%s finished in %.2fs total",
            _short(selected_run_id),
            time.perf_counter() - load_t0,
        )

        if not run_data:
            st.error("Failed to load run data.")
            return

        st.session_state[SS["run_data_store"]][selected_run_id] = run_data
        st.session_state[SS["loaded_run_id"]] = selected_run_id
        st.session_state[SS["error_df"]] = run_data.error_df
        st.session_state[SS["model_coverage_df"]] = run_data.model_coverage_df
        st.session_state[SS["input_coverage_df"]] = run_data.input_coverage_df
        set_current_run(selected_run_id, run_name)

    # --- Main content ---
    loaded_run_id = st.session_state.get(SS["loaded_run_id"]) or g.get("current_run_id")
    if not loaded_run_id:
        st.info("Select a run in the sidebar, then click **Load data**.")
        return

    run_data: RunData | None = st.session_state[SS["run_data_store"]].get(loaded_run_id)
    if not run_data or not hasattr(run_data, "has_failed_mutations_artifact"):
        # Also treat a stale (pre-schema-change) cached RunData instance as
        # "not loaded" so it gets rebuilt with the current, complete schema
        # instead of surfacing an AttributeError deeper in the render path.
        metrics = collect_run_metrics(loaded_run_id)
        try:
            run_name = id_to_name.get(loaded_run_id, loaded_run_id[:8])
        except Exception:
            run_name = loaded_run_id[:8]
        run_data = prepare_run_data(loaded_run_id, run_name, metrics)
        if run_data:
            st.session_state[SS["run_data_store"]][loaded_run_id] = run_data
            st.session_state[SS["error_df"]] = run_data.error_df
            st.session_state[SS["model_coverage_df"]] = run_data.model_coverage_df
            st.session_state[SS["input_coverage_df"]] = run_data.input_coverage_df
        else:
            st.error("No data available. Please reload.")
            return

    # --- Render page ---
    render_page_header(run_data)
    render_results(run_data)
    render_data_availability(run_data)

    # --- Tabs: Configuration | Failed Mutations | Profiling ---
    tab_config, tab_failed_mutations, tab_profiling = st.tabs(
        ["⚙️ Configuration", "⚠️ Failed Mutations", "🔬 Profiling"]
    )

    with tab_config:
        render_configuration(run_data)

    with tab_failed_mutations:
        render_failed_mutations(run_data)

    with tab_profiling:
        if run_data.has_profile:
            profile_path = run_data.local_paths.get(ARTIFACT_FILES["profile"])
            if not profile_path:
                st.caption(
                    "Profiling data was recorded for this run. It is not downloaded "
                    "automatically (it can be large) - click below to fetch it."
                )
                if st.button("📥 Download profile data", key="dl_profile_btn"):
                    with st.spinner("Downloading profile data…"):
                        profile_path = _ensure_profile_downloaded(run_data)
                    if profile_path:
                        st.rerun()
                    else:
                        st.error("Failed to download profile data (see server logs for details).")
            if profile_path:
                st.button(
                    "Launch SnakeViz",
                    on_click=run_snakeviz,
                    args=(profile_path,),
                    disabled=st.session_state.get(SS["snakeviz_process"]) is not None,
                )
                if st.session_state.get(SS["snakeviz_process"]):
                    st.caption("SnakeViz is running.")
        else:
            st.info("No profiling data for this run.")


if __name__ == "__main__":
    main()
