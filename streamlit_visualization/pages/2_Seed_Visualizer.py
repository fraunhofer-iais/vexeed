# ============================================================================
# File: streamlit_visualization/pages/2_Seed_Visualizer.py
# ============================================================================

"""Error Candidates page: inspect mutation lineages of detected error candidates."""

from __future__ import annotations

import atexit
import difflib
import html as _html
import logging
import math
import os
import re
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"

import joblib
import pandas as pd
import streamlit as st
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from streamlit_visualization.model_container_utils import unload_all_containers
from streamlit_visualization.seed_visualizer_templates import (
    build_arrow_connector_html,
    build_card_footer,
    build_card_header,
    build_card_style,
    build_content_swap_card_html,
    build_diff_html,
    build_height_toggle_card_html,
    build_mutation_operator_html,
    build_shap_html,
    build_static_card_html,
    get_card_hover_styles,
)
from streamlit_visualization.shared_state import get_global_store, get_run_data_cached

# Stop every Docker container that was started once Streamlit exits.
atexit.register(unload_all_containers)

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
# NOTE: `import shap` used to sit at module level here. `shap` transitively
# pulls in numba/llvmlite, scikit-learn, etc. and can take several seconds to
# import - a cost that used to be paid just by *opening this page*, even
# though most seed inspections never touch SHAP at all (and even when they
# do, `load_shap_values` below only needs `joblib.load`, not `shap` itself).
# It is now imported lazily inside `compute_shap_for_seed`, the one code path
# that actually needs it. This logger makes that (and other) lazy/one-time
# costs visible in the server logs instead of silently adding up.
logger = logging.getLogger("streamlit_visualization.seed_visualizer")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S")
    )
    logger.addHandler(_handler)
    logger.propagate = False


# #############################################################################
# Favorites Management
# #############################################################################
def initialize_favorites_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'Favorite' boolean column to a DataFrame if it does not exist.

    This initializer ensures downstream UI and persistence logic can
    rely on a consistent schema, with a guaranteed 'Favorite' flag.

    Args:
        df (pandas.DataFrame): Input DataFrame representing the test corpus.

    Returns:
        pandas.DataFrame: The same DataFrame with a 'Favorite' column
        present. If the column was missing, it is created and filled
        with False by default.

    Notes:
        The input DataFrame is modified in place and also returned for convenience.
    """
    if "Favorite" not in df.columns:
        df["Favorite"] = False
    return df


def toggle_favorite_session(df: pd.DataFrame, index: int) -> pd.DataFrame:
    """
    Toggle the 'Favorite' flag for a single row in the current session.

    This is a session-only change; no artifacts are written to MLflow.
    Use `save_dataframe_to_csv` to persist favorites to the run artifacts.

    Args:
        df (pandas.DataFrame): DataFrame containing a 'Favorite' column.
        index (int): Row index to toggle.

    Returns:
        pandas.DataFrame: The same DataFrame with the specified row's
        'Favorite' value inverted.
    """
    df.loc[index, "Favorite"] = not bool(df.loc[index, "Favorite"])
    return df


def save_dataframe_to_csv(df: pd.DataFrame, run_id: str) -> bool:
    """
    Persist the DataFrame to MLflow as defectcorpus/defectcorpus.csv.

    The function downloads the run's artifact directory, overwrites the
    defectcorpus.csv on disk, and logs it back to the run. MLflow logging is
    temporarily silenced during the operation. Cached run data is invalidated
    so future reads pick up the updated artifact.

    Args:
        df (pandas.DataFrame): DataFrame to persist. Typically includes a
            'Favorite' column alongside seed metadata.
        run_id (str): Target MLflow run identifier.

    Returns:
        bool: True if the artifact was saved successfully; False otherwise.

    Notes:
        On failure, a Streamlit error is displayed and False is returned.
    """
    try:
        import mlflow
        from mlflow import artifacts

        mlflow_logger = logging.getLogger("mlflow")
        original_level = mlflow_logger.level
        mlflow_logger.setLevel(logging.ERROR)

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            datapath = artifacts.download_artifacts(run_id=run_id, artifact_path="")
            csv_path = os.path.join(datapath, "defectcorpus", "defectcorpus.csv")

            df.to_csv(csv_path, sep=";", index=False)

            with mlflow.start_run(run_id=run_id):
                mlflow.log_artifact(csv_path, artifact_path="defectcorpus")

        mlflow_logger.setLevel(original_level)
        # Invalidate cached run-data so the updated CSV is reloaded later
        try:
            from streamlit_visualization.shared_state import get_run_data_cached as _get_rdc

            _get_rdc.clear()
        except Exception:
            pass
        return True
    except Exception as e:
        if "mlflow_logger" in locals() and "original_level" in locals():
            mlflow_logger.setLevel(original_level)
        st.error(f"Could not save favorites to MLflow. Error: {e}")
        return False


def artifact_exists(client: MlflowClient, run_id: str, artifact_path: str) -> bool:
    """
    Check whether an artifact path exists for a given MLflow run.

    For this application's artifact layout, comparing the path and prefix
    of top-level items is sufficient to determine existence.

    Args:
        client (mlflow.MlflowClient): MLflow tracking client used to query artifacts.
        run_id (str): MLflow run ID.
        artifact_path (str): Relative artifact path to probe under the run's root.

    Returns:
        bool: True if the artifact path exists (or is a prefix of an existing
        directory); False otherwise.
    """
    try:
        items = client.list_artifacts(run_id)
        return any(
            it.path == artifact_path or it.path.startswith(artifact_path + "/") for it in items
        )
    except MlflowException:
        return False


###############################################################################
# Diff Computation
###############################################################################

_TOKEN_REGEX = re.compile(
    r"""
        \w+(?:'\w+)*           # words with optional apostrophes
      | <br\s*/?>              # <br>, <BR />, <Br/>, …
      | \d+\.\d+ | \d+         # numbers (float or int)
      | [^\w\s]                # punctuation / symbols / emojis
    """,
    re.IGNORECASE | re.VERBOSE,
)


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    """
    Tokenize text and return tokens with their character spans.

    Tokens include:
    - Words with optional apostrophes (e.g., "I'm", "we'll")
    - <br> tags (case-insensitive, with optional self-closing slash)
    - Numbers (integers and decimals)
    - Punctuation, symbols, and emojis

    Whitespace is not captured so original spacing is preserved via the
    character spans.

    Args:
        text (str): Input string to tokenize.

    Returns:
        list[tuple[str, int, int]]: A list of (token, start, end) tuples,
        where indices are 0-based offsets into the original string.

    Examples:
        >>> tokenize_with_spans("I'm happy.")
        [("I'm", 0, 3), ("happy", 4, 9), (".", 9, 10)]
    """
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_REGEX.finditer(text)]


def _diff_html(old: str, new: str, context: int = 16) -> str:
    """Word-level inline diff; equal runs longer than 2×context tokens are collapsed.

    Args:
        old: Text from the previous step.
        new: Text from the current step.
        context: Number of context tokens to keep on each side of a change.

    Returns:
        HTML string — removals in red with strikethrough, additions in green.
    """
    old_toks = [tok for tok, _, _ in tokenize_with_spans(old)]
    new_toks = [tok for tok, _, _ in tokenize_with_spans(new)]

    ops = difflib.SequenceMatcher(None, old_toks, new_toks, autojunk=False).get_opcodes()
    return build_diff_html(ops, old_toks, new_toks, context)


###############################################################################
# Text Search Filtering
###############################################################################


def _get_search_columns(df: pd.DataFrame) -> list[str]:
    """
    Resolve which columns of the test-corpus DataFrame hold searchable seed text.

    Includes the well-known text columns (original, pre-mutation, current) plus
    any bounded mutation-history text columns (``History_Text_2``,
    ``History_Text_3``, ...) present when the run was recorded with
    ``history_depth > 1``.

    Args:
        df (pandas.DataFrame): The test-corpus DataFrame.

    Returns:
        list[str]: Column names to search against, restricted to those that
        actually exist in ``df``.
    """
    candidates = ["Original_Text", "Mutated_From", "Current_Text"]
    candidates += [c for c in df.columns if c.startswith("History_Text_")]
    return [c for c in candidates if c in df.columns]


def _search_mask(df: pd.DataFrame, columns: list[str], term_lower: str) -> pd.Series:
    """
    Vectorized, case-insensitive substring search across multiple columns.

    Replaces a previous per-row ``DataFrame.apply(axis=1)`` implementation:
    calling a Python function once per row is comparatively slow for larger
    corpora since every row pays Python function-call overhead. Using
    pandas' vectorized ``str.contains`` per column (and OR-combining the
    resulting boolean masks) does the same substring check with far less
    interpreter overhead, which matters here because this runs on every
    keystroke in the search box.

    Args:
        df (pandas.DataFrame): The test-corpus DataFrame (already filtered
            by any earlier steps).
        columns (list[str]): Column names to search within.
        term_lower (str): The already-lowercased search term.

    Returns:
        pandas.Series[bool]: True for rows where any of ``columns`` contains
        ``term_lower`` (case-insensitively).
    """
    mask = pd.Series(False, index=df.index)
    for col in columns:
        mask = mask | df[col].astype(str).str.lower().str.contains(
            term_lower, regex=False, na=False
        )
    return mask


###############################################################################
# SHAP Helpers
###############################################################################


@st.cache_data(show_spinner=False)
def load_shap_values(run_id: str, selected_idx: int) -> dict | None:
    """
    Load precomputed SHAP values for a given seed index.

    The function expects two artifacts under `shap_values/`:
    - `{index}_prev.joblib` for the text before the last mutation
    - `{index}_curr.joblib` for the text after the last mutation

    Note: SHAP values are stored in logit space.

    This deliberately only needs `joblib` (not `shap` itself) - unpickling a
    `shap.Explanation` object makes Python's pickle machinery import whatever
    it needs automatically, so no top-level `import shap` is required here.

    Args:
        run_id (str): MLflow run ID.
        selected_idx (int): Seed index whose SHAP values to load.

    Returns:
        dict | None: A dictionary with keys `{'prev', 'current'}` mapping to
        precomputed SHAP objects, or None if unavailable.
    """
    client = MlflowClient()

    if not artifact_exists(client, run_id, "shap_values"):
        return None

    try:
        with tempfile.TemporaryDirectory() as tmp:
            rel_prev = f"shap_values/{selected_idx}_prev.joblib"
            rel_curr = f"shap_values/{selected_idx}_curr.joblib"

            path_prev = client.download_artifacts(run_id, rel_prev, dst_path=tmp)
            path_curr = client.download_artifacts(run_id, rel_curr, dst_path=tmp)

            shap_prev = joblib.load(path_prev)
            shap_curr = joblib.load(path_curr)

        return {"prev": shap_prev, "current": shap_curr}
    except MlflowException:
        return None


def compute_shap_for_seed(run_id: str, prev_text: str, curr_text: str) -> dict | None:
    """
    Compute SHAP values on-the-fly for a single seed.

    Used when precomputed campaign-wide SHAP values are unavailable. This
    function spins up a connection to the model container and computes
    token-level SHAP explanations for the provided texts.

    Args:
        run_id (str): MLflow run ID (used to obtain the model container).
        prev_text (str): Text before the last mutation.
        curr_text (str): Text after the last mutation.

    Returns:
        dict | None: A dictionary with keys `{'prev', 'current'}` mapping to
        SHAP Explanation objects, or None on failure.
    """
    # `shap` is heavy (numba/llvmlite, scikit-learn, ...) and only needed on
    # this on-demand, already-slow fallback path (SHAP computed live via the
    # model container) - see the module-level logging note above.
    shap_import_t0 = time.perf_counter()
    import shap

    logger.info("Lazily imported `shap` in %.2fs", time.perf_counter() - shap_import_t0)

    from streamlit_visualization.model_container_utils import get_model_container
    from streamlit_visualization.shapley import _ShapTokenizer, build_predict_logits

    try:
        wrapper = get_model_container(run_id)
        tokenizer = _ShapTokenizer(wrapper)
        masker = shap.maskers.Text(tokenizer)
        predict_fn = build_predict_logits(wrapper)

        explainer = shap.Explainer(
            predict_fn, masker, output_names=["NEGATIVE", "POSITIVE"], silent=True
        )
        shap_prev = explainer([prev_text])
        shap_curr = explainer([curr_text])

        return {"prev": shap_prev, "current": shap_curr}
    except Exception as e:
        st.error(f"Failed to compute SHAP values: {e}")
        return None


def get_shap_output_names(*shap_values_objs) -> list[str]:
    """
    Resolve the list of output-class names to offer in the "Explain class"
    selector, from whichever SHAP Explanation object(s) are available.

    Per-class attribution (see `seed_visualizer_templates.build_shap_html`)
    requires a concrete class to explain rather than an implicit
    POSITIVE-vs-NEGATIVE margin, so the UI must always know which class
    names are valid for the currently loaded SHAP values.

    Args:
        *shap_values_objs: Any number of SHAP Explanation objects (or None).
            The first one exposing a non-empty `output_names` wins.

    Returns:
        list[str]: Output class names, e.g. ``["NEGATIVE", "POSITIVE"]``.
        Falls back to ``["POSITIVE"]`` if none of the objects carry
        `output_names` (keeps the page usable even for older artifacts).
    """
    for sv in shap_values_objs:
        if sv is None:
            continue
        names = list(getattr(sv, "output_names", []) or [])
        if names:
            return [str(n) for n in names]
    raise ValueError("No Class name found")


###############################################################################
# Streamlit Helpers
###############################################################################
def plot_shap_text_html(
    shap_values, class_name: str = "POSITIVE", top_k: int = 10, unique_id: str | None = None
) -> str:
    """
    Create an HTML visualization with:

    1. Diverging bar chart showing the top tokens that raise/lower
       `class_name`'s own logit (per-class attribution — no arbitrary
       rival class, valid for any number of output classes)
    2. Inline token highlighting with connected subword tokens
    3. Bundling of consecutive tokens with same SHAP values
    4. Interactive highlighting between bar chart and text
    5. Balanced coloring: low impact tokens have subtle color, high impact are vivid but readable
    6. Total contribution summary: per-class logits/softmax table plus a
       base + word-effects = logit ledger for the explained class

    Dark mode optimized with coral red (raises the logit) and cyan
    (lowers the logit) colors.

    Note: All SHAP values are in logit space. The predicted class is the
    ``argmax`` of all classes' logits, and confidence is the softmax
    probability of that winning class — both independent of which class
    is being explained here.

    Args:
        shap_values: SHAP Explanation object (e.g., from explainer([text])).
                    Values should be in logit space.
        class_name: Output class whose own logit is explained (default "POSITIVE").
            Must be one of `shap_values.output_names`.
        top_k: Number of top tokens to show in the summary bar chart per side.
        unique_id: Optional unique identifier for DOM elements. If None, one is generated.

    Returns:
        str: HTML string suitable for rendering with st.html.
    """
    return build_shap_html(shap_values, class_name, top_k, unique_id)


###############################################################################
# Mutation History
###############################################################################


def _safe_float(v) -> float:
    """Coerce *v* to float; return NaN on any failure."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _is_filler(val, orig_text: str) -> bool:
    """
    Return True when *val* represents an unfilled / default history slot.

    Args:
        val: Cell value to test.
        orig_text: The original text of the seed used as the baseline sentinel.

    Returns:
        bool: True if *val* should be treated as an empty/filler slot.
    """
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "nat"):
        return True
    return s == str(orig_text).strip()


def build_mutation_chain(seed: pd.Series) -> list[dict]:
    """Reconstruct the ordered mutation chain from a test-corpus row."""
    true_label = str(seed.get("Label", ""))
    orig_text = str(seed.get("Original_Text", "") or "")

    def _is_f(val) -> bool:
        return _is_filler(val, orig_text)

    steps: list[dict] = []
    steps.append(
        dict(
            label="Original",
            text=orig_text,
            prediction=true_label,
            confidence=_safe_float(seed.get("Original_Prediction_Prob")),
            mutation_to_next=None,
        )
    )

    hist_ks = sorted(
        (int(c.split("_")[-1]) for c in seed.index if c.startswith("History_Text_")),
        reverse=True,
    )

    orig_to_first_mut: str | None = None

    for k in hist_ks:
        text = str(seed.get(f"History_Text_{k}", "") or "")
        out_mut_raw = str(seed.get(f"History_Mut_{k - 1}", "") or "")
        if _is_f(text):
            if not _is_f(out_mut_raw):
                orig_to_first_mut = out_mut_raw
            continue
        steps.append(
            dict(
                label="Intermediate Step",
                text=text,
                prediction=None,
                confidence=float("nan"),
                mutation_to_next=None if _is_f(out_mut_raw) else out_mut_raw,
            )
        )

    steps[0]["mutation_to_next"] = orig_to_first_mut

    prev_text = str(seed.get("Mutated_From", "") or "")
    last_mut = str(seed.get("Last_Mutation", "") or "") or None

    if not _is_f(prev_text):
        steps.append(
            dict(
                label="Before Last Mutation",
                text=prev_text,
                prediction=str(seed.get("Last_Prediction", "")),
                confidence=_safe_float(seed.get("Last_Prediction_Prob")),
                mutation_to_next=last_mut,
            )
        )
    else:
        steps[-1]["mutation_to_next"] = last_mut

    steps.append(
        dict(
            label="Defect ⚠",
            text=str(seed.get("Current_Text", "") or ""),
            prediction=str(seed.get("Current_Prediction", "")),
            confidence=_safe_float(seed.get("Current_Prediction_Prob")),
            mutation_to_next=None,
        )
    )

    return steps


def _fill_confidences(steps: list[dict], run_id: str) -> list[dict]:
    """Score intermediate steps (confidence == NaN) via the model container.

    Args:
        steps: Chain list from :func:`build_mutation_chain`.
        run_id: MLflow run ID.

    Returns:
        The same list with ``prediction`` and ``confidence`` filled in.
    """
    from streamlit_visualization.model_container_utils import get_model_container

    missing = [
        (i, s["text"])
        for i, s in enumerate(steps)
        if math.isnan(s["confidence"]) and s["text"].strip()
    ]
    if not missing:
        return steps

    try:
        wrapper = get_model_container(run_id)
        idxs, texts = zip(*missing)
        result = wrapper.predict(
            list(texts),
            params={"return_logits": False, "return_activations": False, "batch_size": 64},
        )
        for idx, pred, prob in zip(idxs, result["predictions"], result["probabilities"]):
            steps[idx]["prediction"] = pred
            steps[idx]["confidence"] = float(prob)
    except Exception as exc:
        st.warning(f"Could not compute missing confidences: {exc}")

    return steps


def render_mutation_history(seed: pd.Series, run_id: str) -> None:
    """Render the full mutation-history panel for one test-corpus row.

    Each step card is itself clickable — clicking anywhere on the card
    expands collapsed ``…(N unchanged)…`` regions into the full text,
    animated with CSS ``grid-template-rows`` transitions.

    Args:
        seed: One row from the test-corpus DataFrame.
        run_id: MLflow run ID (used only when computing missing confidences).
    """
    true_label = str(seed.get("Label", ""))
    has_history_cols = any(c.startswith("History_Text_") for c in seed.index)

    cache_key = f"_mutation_chain_{seed.name}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = build_mutation_chain(seed)
    steps: list[dict] = st.session_state[cache_key]

    # ── Notice ─────────────────────────────────────────────────────────── #
    n_missing = sum(1 for s in steps if math.isnan(s["confidence"]))
    if n_missing:
        col_info, col_btn = st.columns([0.75, 0.25])
        col_info.info(
            f"{n_missing} intermediate step(s) have no stored confidence. "
            "Use the button to score them via the model container."
        )
        if col_btn.button("Compute missing confidences", key=f"btn_conf_{seed.name}"):
            with st.spinner("Running inference on intermediate steps …"):
                st.session_state[cache_key] = _fill_confidences(steps, run_id)
            st.rerun()

    if not has_history_cols:
        st.caption(
            "Run recorded with `history_depth=1` — only the last mutation step is available. "
            "Set `history_depth > 1` in `config.yml` to capture deeper chains."
        )

    # ── Confidence trajectory ───────────────────────────────────────────── #
    traj_records = [
        {
            "step_idx": i,
            "step_label": f"Step {i} · {s['label']}",
            "confidence": s["confidence"],
        }
        for i, s in enumerate(steps)
        if not math.isnan(s["confidence"])
    ]

    # Only show chart once every step has a confidence score
    if len(traj_records) >= 2 and n_missing == 0:
        import altair as alt

        st.markdown("##### Confidence Trajectory")

        conf_values = [r["confidence"] for r in traj_records]
        spread = max(conf_values) - min(conf_values)
        padding = max(spread * 0.25, 0.03)
        y_min = max(0.0, min(conf_values) - padding)
        y_max = min(1.0, max(conf_values) + padding)

        traj_df = pd.DataFrame(traj_records)

        chart = (
            alt.Chart(traj_df)
            .mark_line(
                point=alt.OverlayMarkDef(size=80, filled=True),
                strokeWidth=2,
            )
            .encode(
                x=alt.X(
                    "step_idx:O",
                    axis=alt.Axis(title="", labelExpr="datum.label", labelAngle=0),
                ),
                y=alt.Y(
                    "confidence:Q",
                    scale=alt.Scale(domain=[y_min, y_max]),
                    axis=alt.Axis(title="Confidence", format=".3f"),
                ),
                tooltip=[
                    alt.Tooltip("step_label:N", title="Step"),
                    alt.Tooltip("confidence:Q", format=".4f", title="Confidence"),
                ],
            )
            .properties(height=260)
        )

        st.altair_chart(chart, width="stretch")

    elif n_missing > 0:
        st.caption(
            "📊 Confidence trajectory will appear here once all missing confidences "
            "are computed — click **Compute missing confidences** above."
        )

    # ── Step cards with arrow connectors ───────────────────────────────── #
    st.markdown("##### Step-by-Step Mutation Chain")

    for i, step in enumerate(steps):
        is_defect = "Defect" in step["label"]

        # ── Arrow row between consecutive nodes ───────────────────────── #
        if i > 0:
            prev = steps[i - 1]
            prev_conf = prev["confidence"]
            this_conf = step["confidence"]

            delta = (
                this_conf - prev_conf
                if not (math.isnan(this_conf) or math.isnan(prev_conf))
                else float("nan")
            )
            flipped = (
                step["prediction"]
                and prev["prediction"]
                and step["prediction"] not in ("", "nan", "None")
                and prev["prediction"] not in ("", "nan", "None")
                and step["prediction"] != prev["prediction"]
            )

            if flipped:
                badge, bg_col, txt_col = "Label Flip 🔴", "#cc2222", "#fff"
            elif math.isnan(delta):
                badge, bg_col, txt_col = "Δ n/a", "#444", "#aaa"
            elif abs(delta) > 0.3:
                badge = f"High  Δ {delta:+.3f} 🟠"
                bg_col, txt_col = "#cc6600", "#fff"
            elif abs(delta) > 0.1:
                badge = f"Mid  Δ {delta:+.3f} 🟡"
                bg_col, txt_col = "#aa8800", "#000"
            else:
                badge = f"Low  Δ {delta:+.3f} 🟢"
                bg_col, txt_col = "#336633", "#fff"

            out_mut = prev.get("mutation_to_next") or ""
            arrow_mut_html = build_mutation_operator_html(out_mut if out_mut else None)

            st.markdown(
                build_arrow_connector_html(arrow_mut_html, badge, bg_col, txt_col),
                unsafe_allow_html=True,
            )

        # ── Node card ─────────────────────────────────────────────────── #
        conf_str = f"{step['confidence']:.4f}" if not math.isnan(step["confidence"]) else "n/a"
        pred = step["prediction"] or "—"
        pred_color = (
            "#55dd55"
            if pred == true_label
            else "#ff5555"
            if pred not in ("—", "", "None", "nan")
            else "#aaa"
        )

        # Deterministic CSS-safe id
        c = f"sc{abs(hash((str(seed.name), i))) % 10_000_000:07d}"

        card_style = build_card_style(is_defect)
        hover_border, hover_glow = get_card_hover_styles(is_defect)
        hdr = build_card_header(i, step["label"], c, is_expandable=True)
        ftr = build_card_footer(pred, pred_color, conf_str)

        # ── Build collapsed / expanded text ───────────────────────────── #
        if i == 0:
            full_html = _html.escape(step["text"]).replace("\n", "<br>")
            collapsed_html = full_html
            expanded_html = full_html
            default_max_h = "none"
            is_expandable = False
        else:
            collapsed_html = _diff_html(steps[i - 1]["text"], step["text"], context=16)
            expanded_html = _diff_html(steps[i - 1]["text"], step["text"], context=10**9)
            default_max_h = "180px"
            content_differs = collapsed_html != expanded_html
            is_expandable = content_differs or len(step["text"]) > 300

        # Rebuild header with correct expandability
        hdr = build_card_header(i, step["label"], c, is_expandable)

        # ── Render card ───────────────────────────────────────────────── #
        if not is_expandable:
            st.markdown(
                build_static_card_html(
                    css_id=c,
                    hdr=hdr,
                    content_html=collapsed_html,
                    ftr=ftr,
                    card_style=card_style,
                    max_height=default_max_h,
                    hover_border=hover_border,
                    hover_glow=hover_glow,
                ),
                unsafe_allow_html=True,
            )
        elif collapsed_html != expanded_html:
            st.markdown(
                build_content_swap_card_html(
                    css_id=c,
                    card_style=card_style,
                    hdr=hdr,
                    collapsed_html=collapsed_html,
                    expanded_html=expanded_html,
                    ftr=ftr,
                    default_max_h=default_max_h,
                    hover_border=hover_border,
                    hover_glow=hover_glow,
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                build_height_toggle_card_html(
                    css_id=c,
                    card_style=card_style,
                    hdr=hdr,
                    content_html=collapsed_html,
                    ftr=ftr,
                    default_max_h=default_max_h,
                    hover_border=hover_border,
                    hover_glow=hover_glow,
                ),
                unsafe_allow_html=True,
            )


###############################################################################
# Streamlit Page
###############################################################################
def main() -> None:
    """
    Launch the Seed Visualizer Streamlit page.

    The page supports:
    - Mutation history as the main content with step-by-step diff cards
    - Confidence trajectory chart
    - Interactive token-level SHAP visualizations (before & after last mutation),
      using per-class attribution: pick any output class from a selector and see
      exactly what raises/lowers *that* class's own logit. Works for binary and
      multiclass models alike — prediction/confidence are computed once via
      argmax/softmax over all classes, independent of which class is explained.
    - Favorites management with in-session toggling and MLflow persistence
    - Filtering by mutation type with quick Select All / Clear controls
    - Filtering by searching inside seed text (original, pre-mutation, current,
      and any recorded mutation-history text)

    Performance note: this function reruns end-to-end on every widget
    interaction (Streamlit's execution model). The working test-corpus
    DataFrame is therefore only (re)initialized once per run_id - see the
    ``needs_init`` block below - instead of being re-copied on every rerun,
    and the filter pipeline avoids an extra full-corpus copy for the same
    reason.
    """
    st.set_page_config(layout="wide")
    st.title("🌱 Error Candidates")

    # Resolve run_id from shared/global state.
    run_id = get_global_store().get("current_run_id") or st.session_state.get("loaded_run_id")
    st.session_state["error_variable_name"] = get_global_store().get("error_variable_name")

    if not run_id:
        st.error("No run selected. Please load a run in Overview first.")
        st.stop()

    shared = get_run_data_cached(run_id)

    # Persist mutation-type availability and list for this tab/session
    st.session_state["has_mutation_types"] = bool(shared.get("has_mutation_types", False))
    st.session_state["mutation_types"] = list(shared.get("mutation_types") or [])

    # ── Initialize (or reuse) the working copy of the test corpus ──────── #
    # Previously this ran `test_df.copy()` (twice!) on EVERY rerun of this
    # script - i.e. on every seed selection, checkbox toggle, or card
    # expand/collapse click, since Streamlit reruns the whole page each time.
    # For a large corpus that is a real, easily-avoidable cost paid over and
    # over for zero benefit after the first run. Now it only happens once per
    # run_id (tracked via `_error_df_run_id`) and is otherwise reused as-is.
    needs_init = (
        st.session_state.get("error_df") is None
        or st.session_state.get("_error_df_run_id") != run_id
        or "Favorite" not in st.session_state["error_df"].columns
    )

    if needs_init:
        init_t0 = time.perf_counter()
        test_df = shared.get("error_df")

        if test_df is None or test_df.empty:
            st.warning("No potential defects found in this campaign.")
            st.stop()

        test_df = test_df.copy()

        # Ensure 'mutation_type' is available if shared computed it (no recompute here)
        if "mutation_type" not in test_df.columns and "Last_Mutation" in test_df.columns:
            try:
                from streamlit_visualization.shared_state import extract_mutation_type

                test_df["mutation_type"] = test_df["Last_Mutation"].apply(extract_mutation_type)
            except Exception:
                pass

        test_df = initialize_favorites_column(test_df)
        st.session_state["error_df"] = test_df
        st.session_state["_error_df_run_id"] = run_id
        logger.info(
            "Initialized working test-corpus copy for run=%s (%d rows) in %.3fs",
            run_id[:8],
            len(test_df),
            time.perf_counter() - init_t0,
        )
    elif st.session_state["error_df"] is None or st.session_state["error_df"].empty:
        st.warning("No potential defects found in this campaign.")
        st.stop()

    st.session_state["model_coverage_df"] = shared.get("model_coverage_df")
    st.session_state["input_coverage_df"] = shared.get("input_coverage_df")

    # ------------------------------ Filters ---------------------------------
    col_filters, col_stats = st.columns([0.7, 0.3])

    with col_filters:
        has_types = bool(st.session_state.get("has_mutation_types", False))

        if has_types:
            # Mutation type filter
            if "mutation_type" in st.session_state["error_df"].columns:
                types_series = st.session_state["error_df"]["mutation_type"].astype(str)
            elif "Last_Mutation" in st.session_state["error_df"].columns:
                types_series = st.session_state["error_df"]["Last_Mutation"].astype(str)
            else:
                types_series = pd.Series([], dtype=str)

            all_mutation_types = sorted(
                {str(x).strip() for x in types_series.dropna().unique() if str(x).strip()}
            )

            # Initialize/sanitize selection BEFORE rendering widget
            if "mutation_type_multiselect" not in st.session_state:
                st.session_state["mutation_type_multiselect"] = all_mutation_types
            else:
                st.session_state["mutation_type_multiselect"] = [
                    t
                    for t in st.session_state["mutation_type_multiselect"]
                    if t in all_mutation_types
                ]

            # Row: label on the left, buttons on the right
            lbl_col, sel_all_col, clear_col = st.columns([0.6, 0.2, 0.2])
            with lbl_col:
                st.markdown("Filter by mutation type:")
            with sel_all_col:
                if st.button("Select All", key="btn_mut_sel_all", width="stretch"):
                    st.session_state["mutation_type_multiselect"] = all_mutation_types
                    st.rerun()
            with clear_col:
                if st.button("Clear", key="btn_mut_clear", width="stretch"):
                    st.session_state["mutation_type_multiselect"] = []
                    st.rerun()

            # Dropdown (hide label so buttons align with the label above)
            st.multiselect(
                "Filter by mutation type",
                options=all_mutation_types,
                key="mutation_type_multiselect",
                help="If none are selected, no seeds will be shown.",
                label_visibility="collapsed",
            )
        else:
            st.caption("No mutation types available for this run.")

        # Text search across seed content (original, pre-mutation, current, history)
        if "text_search" not in st.session_state:
            st.session_state["text_search"] = ""
        st.text_input(
            "Search inside text (case-insensitive)",
            key="text_search",
            help=(
                "Filters seeds whose original, pre-mutation, current, or "
                "mutation-history text contains this phrase."
            ),
        )

        # Checkbox directly under the dropdown
        if "favorites_only" not in st.session_state:
            st.session_state["favorites_only"] = False
        st.checkbox("Show favorites only", key="favorites_only")

    # ------------------------------ Apply filters ---------------------------
    # No `.copy()` here: every filter step below already returns a new
    # DataFrame (boolean-mask indexing never mutates the source), and nothing
    # after this point writes back into `filtered_df` in place. Skipping the
    # upfront full-corpus copy removes another needless allocation that used
    # to happen on every single rerun.
    filtered_df = st.session_state["error_df"]

    # Favorites filter
    show_favorites_only = st.session_state.get("favorites_only", False)
    if show_favorites_only:
        filtered_df = filtered_df[filtered_df["Favorite"] == True]

    # Mutation-type filter (only if the run has mutation types)
    has_types = bool(st.session_state.get("has_mutation_types", False))
    if has_types:
        selected_types = st.session_state.get("mutation_type_multiselect", [])
        col_for_filter = (
            "mutation_type" if "mutation_type" in filtered_df.columns else "Last_Mutation"
        )

        if isinstance(selected_types, list) and len(selected_types) > 0:
            filtered_df = filtered_df[filtered_df[col_for_filter].astype(str).isin(selected_types)]
        else:
            filtered_df = filtered_df.iloc[0:0]

    # Text search filter (original, pre-mutation, current, and history text columns)
    search_term = st.session_state.get("text_search", "").strip()
    if search_term:
        search_columns = _get_search_columns(filtered_df)
        term_lower = search_term.lower()
        if search_columns:
            filtered_df = filtered_df[_search_mask(filtered_df, search_columns, term_lower)]
        else:
            filtered_df = filtered_df.iloc[0:0]

    # If nothing matches, keep UI interactive
    if filtered_df.empty:
        st.warning(
            "No seeds match the current filters. Adjust favorites, mutation types, or search."
        )
        return

    # ---------------------------- Seed selector -----------------------------
    def _fmt(i: int) -> str:
        is_fav = bool(st.session_state["error_df"].loc[i, "Favorite"])
        star = "⭐ " if is_fav else ""
        text = st.session_state["error_df"].loc[i, "Current_Text"]
        snippet = str(text)
        if isinstance(text, str) and len(text) > 150:
            snippet = f"{text[:150]}..."
        return f"{star}{i} | {snippet}"

    def _on_seed_change():
        """Callback when user selects a different seed - clear SHAP state."""
        st.session_state["shap_values"] = None
        st.session_state["shap_loaded"] = False
        st.session_state["shap_computed"] = False

    options = filtered_df.index.tolist()

    # Initialize/validate the selector state before rendering
    if "selected_seed" not in st.session_state:
        st.session_state["selected_seed"] = options[0] if options else None
    elif st.session_state["selected_seed"] not in options:
        st.session_state["selected_seed"] = options[0] if options else None
        _on_seed_change()

    # Compute favorites stats for the metric
    total_count = len(st.session_state["error_df"])
    favorites_count = int(st.session_state["error_df"]["Favorite"].sum())

    sel_col, fav_col = st.columns([0.7, 0.3])
    with sel_col:
        selected_idx = st.selectbox(
            "Select a potential defect to analyse:",
            options,
            format_func=_fmt,
            key="selected_seed",
            on_change=_on_seed_change,
        )
    with fav_col:
        st.metric("Favorites", f"{favorites_count}/{total_count}")

    seed = st.session_state["error_df"].loc[selected_idx]

    # --------------------------- Favorite controls ----------------------------
    col_fav1, col_fav2, _ = st.columns([0.35, 0.35, 0.3])

    with col_fav1:
        cur_fav = bool(st.session_state["error_df"].loc[selected_idx, "Favorite"])
        label = "⭐ Remove from favorites (session)" if cur_fav else "☆ Add to favorites (session)"
        if st.button(label, key="toggle_favorite_session_btn"):
            st.session_state["error_df"] = toggle_favorite_session(
                st.session_state["error_df"], selected_idx
            )
            st.success("Updated favorites in session.")
            st.rerun()

    with col_fav2:
        if st.button("💾 Sync favorites with MLflow", key="save_favorites_mlflow_btn"):
            with st.spinner("Saving favorites to MLflow..."):
                ok = save_dataframe_to_csv(st.session_state["error_df"], run_id)
            if ok:
                st.success("Favorites saved to MLflow (defectcorpus.csv).")
            else:
                st.error("Failed to save favorites to MLflow.")

    # ────────────────────────────────────────────────────────────────────── #
    # Mutation History (main content)
    # ────────────────────────────────────────────────────────────────────── #
    st.divider()
    render_mutation_history(seed, run_id)

    # ────────────────────────────────────────────────────────────────────── #
    # SHAP Explanations (bottom of page)
    # ────────────────────────────────────────────────────────────────────── #
    st.divider()
    st.subheader("SHAP Explanations")

    if not st.session_state.get("shap_loaded"):
        st.info(
            "SHAP values show, per token, how much it raises or lowers a chosen "
            "class's own logit — for the text **before** and **after** the last "
            "mutation."
        )
        if st.button("Load Shapley Values", key="load_shap"):
            with st.spinner("Loading SHAP values …"):
                shap_vals = load_shap_values(run_id, selected_idx)

            if shap_vals is not None:
                st.session_state["shap_values"] = shap_vals
                st.session_state["shap_loaded"] = True
                st.rerun()
            else:
                with st.spinner("Computing SHAP values (this may take a moment) …"):
                    shap_vals = compute_shap_for_seed(
                        run_id,
                        seed.get("Mutated_From", ""),
                        seed.get("Current_Text", ""),
                    )
                if shap_vals is not None:
                    st.session_state["shap_values"] = shap_vals
                    st.session_state["shap_loaded"] = True
                    st.rerun()

    if st.session_state.get("shap_values"):
        sv_prev = st.session_state["shap_values"].get("prev")
        sv_curr = st.session_state["shap_values"].get("current")

        # ── Class selector (per-class attribution; works for any K) ────── #
        available_classes = get_shap_output_names(sv_curr, sv_prev)

        if (
            "shap_class" not in st.session_state
            or st.session_state["shap_class"] not in available_classes
        ):
            st.session_state["shap_class"] = (
                "POSITIVE" if "POSITIVE" in available_classes else available_classes[0]
            )

        selected_class = st.selectbox(
            "Explain class:",
            available_classes,
            key="shap_class",
            help=(
                "Token colours and the ledger below show how much each token "
                "raises or lowers this class's own logit. The predicted class "
                "and its confidence (shown inside each panel) are computed "
                "independently via argmax/softmax over all classes."
            ),
        )

        st.markdown("#### Before Last Mutation")
        if sv_prev is not None:
            html_prev = plot_shap_text_html(
                sv_prev, selected_class, top_k=10, unique_id="shap_prev"
            )
            st.html(html_prev, unsafe_allow_javascript=True)
        else:
            st.warning("SHAP values for 'before last mutation' are not available.")

        st.markdown("#### After Last Mutation")
        if sv_curr is not None:
            html_curr = plot_shap_text_html(
                sv_curr, selected_class, top_k=10, unique_id="shap_curr"
            )
            st.html(html_curr, unsafe_allow_javascript=True)
        else:
            st.warning("SHAP values for 'after last mutation' are not available.")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    main()
