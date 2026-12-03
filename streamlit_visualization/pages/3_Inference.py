"""Interactive inference & mutation-chaining page.

Lets you take a seed from the defect corpus (or arbitrary text), apply
mutations either through an OpenAI-compatible GenAI endpoint or by hand, and
chain those mutations while every intermediate step is scored by the deployed
model. The resulting chain is rendered with the same card/diff/arrow visuals
as the Seed Visualizer page.
"""

from __future__ import annotations

import difflib
import html as _html
import json
import math
import re
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from streamlit_visualization.seed_visualizer_templates import (
    build_arrow_connector_html,
    build_card_footer,
    build_card_header,
    build_card_style,
    build_content_swap_card_html,
    build_diff_html,
    build_height_toggle_card_html,
    build_mutation_operator_html,
    build_static_card_html,
    get_card_hover_styles,
)
from streamlit_visualization.shared_state import get_global_store, get_run_data_cached
from vexeed.infrastructure.genai_client import GenAIClient

st.set_page_config(layout="wide")

# ─────────────────────────────────────────────────────────────────────────────
# Session-state keys / constants
# ─────────────────────────────────────────────────────────────────────────────
SS_API_KEY = "genai_api_key"
SS_BASE_URL = "genai_base_url"
SS_AUTH_OK = "genai_auth_valid"
SS_AUTH_ERR = "genai_auth_error"
SS_MODEL = "genai_model"
SS_MODEL_LIST = "genai_model_list"
SS_TIMEOUT = "genai_timeout"
SS_SHOW_FORM = "genai_show_connection_form"
SS_TOAST = "genai_pending_toast"
SS_CHAIN = "inference_chain"
SS_CHAIN_ORIGIN = "inference_chain_origin"
SS_CANDIDATES = "inference_candidates"
SS_WRAPPER = "model_wrapper"
SS_WORKBENCH = "inference_workbench_mode"
MODE_LLM = "🤖 LLM Mutation"
MODE_MANUAL = "✍️ Manual Mutation"

DEFAULT_MODEL = "Llama-3.1-SauerkrautLM-70b-Instruct-AWQ"
DEFAULT_TIMEOUT = 20.0
VARIATION_SEPARATOR = "@@@"

START_FROM_OPTIONS = {
    "Original text": "Original_Text",
    "Before last mutation": "Mutated_From",
    "Current (defect) text": "Current_Text",
    "Custom text": None,
}


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────
def _resolve_run_id() -> str | None:
    """Return the run id selected in the Overview page."""
    g = get_global_store()
    return g.get("current_run_id") or st.session_state.get("loaded_run_id")


def _safe_float(value: Any) -> float:
    """Coerce *value* to float, returning NaN on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


_TOKEN_REGEX = re.compile(
    r"""
        \w+(?:'\w+)*           # words with optional apostrophes
      | <br\s*/?>              # <br>, <BR />, …
      | \d+\.\d+ | \d+         # numbers
      | [^\w\s]                # punctuation / symbols / emojis
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _tokenize(text: str) -> list[str]:
    """Tokenize *text* the same way the Seed Visualizer diff does."""
    return [m.group(0) for m in _TOKEN_REGEX.finditer(text or "")]


def _diff_html(old: str, new: str, context: int = 16) -> str:
    """Word-level inline diff between *old* and *new* as HTML."""
    old_toks, new_toks = _tokenize(old), _tokenize(new)
    ops = difflib.SequenceMatcher(None, old_toks, new_toks, autojunk=False).get_opcodes()
    return build_diff_html(ops, old_toks, new_toks, context)


def calculate_text_area_height(
    text: str,
    min_height: int = 100,
    max_height: int = 400,
    chars_per_line: int = 110,
    line_height: int = 15,
) -> int:
    """Estimate a comfortable text-area height for *text*."""
    if not text:
        return min_height
    estimated_lines = max(text.count("\n") + 1, len(text) / chars_per_line)
    return max(min_height, min(int(estimated_lines * line_height) + 50, max_height))


def _queue_toast(message: str, icon: str = "ℹ️") -> None:
    """Queue a fading toast notification to be shown on the next render."""
    st.session_state[SS_TOAST] = (message, icon)


def _flush_toast() -> None:
    """Show and consume a queued toast (auto-fades, leaves no UI residue)."""
    pending = st.session_state.pop(SS_TOAST, None)
    if pending:
        st.toast(pending[0], icon=pending[1])


def _mask_key(api_key: str) -> str:
    """Return a masked representation of *api_key* for display."""
    key = api_key or ""
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:4]}…{key[-4:]}"


# ─────────────────────────────────────────────────────────────────────────────
# GenAI client
# ─────────────────────────────────────────────────────────────────────────────
def connect_genai(api_key: str, base_url: str, timeout: float) -> bool:
    """(Re-)initialise the GenAI singleton and validate the API key.

    Args:
        api_key: Plain API key for the OpenAI-compatible endpoint.
        base_url: Base URL of the OpenAI-compatible endpoint. Required.
        timeout: Default per-request timeout in seconds.

    Returns:
        True if the credentials were accepted, False otherwise.
    """
    st.session_state[SS_AUTH_ERR] = None
    GenAIClient.reset()  # singleton: reset so a new spec takes effect
    base_url = base_url.strip()
    if not base_url:
        st.session_state[SS_AUTH_ERR] = "Base URL is required."
        return False
    try:
        client = GenAIClient(
            GenAIClient.Spec(
                base_url=base_url,
                mutation_timeout=float(timeout),
            ),
            api_key=api_key,
        )
        return bool(client.verify_credentials())
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI
        st.session_state[SS_AUTH_ERR] = str(exc)
        GenAIClient.reset()
        return False


def list_models() -> list[str]:
    """Best-effort model listing from the configured endpoint."""
    try:
        client = GenAIClient.get()
        raw = client._client.models.list()
        names = sorted({str(m.id) for m in raw.data})
        return names or [DEFAULT_MODEL]
    except Exception:  # noqa: BLE001
        return [DEFAULT_MODEL]


def render_workbench_selector() -> str:
    """Persistent mode selector for the mutation workbench.

    Unlike ``st.tabs``, the selection is stored in session state and therefore
    survives programmatic ``st.rerun()`` calls (e.g. after appending a step).

    Returns:
        The currently selected workbench mode.
    """
    st.session_state.setdefault(SS_WORKBENCH, MODE_LLM)
    options = [MODE_LLM, MODE_MANUAL]

    if hasattr(st, "segmented_control"):  # Streamlit >= 1.40
        selected = st.segmented_control(
            "Workbench mode",
            options,
            key=SS_WORKBENCH,
            selection_mode="single",
            label_visibility="collapsed",
        )
    else:  # fallback for older Streamlit
        selected = st.radio(
            "Workbench mode",
            options,
            key=SS_WORKBENCH,
            horizontal=True,
            label_visibility="collapsed",
        )

    # segmented_control returns None when the user deselects
    return selected or MODE_LLM


def _parse_variations(response: str, nr_samples: int) -> list[str]:
    """Parse the LLM response into at most *nr_samples* variation strings."""
    text = (response or "").strip()
    chunks = re.split(rf"^\s*{re.escape(VARIATION_SEPARATOR)}\s*$", text, flags=re.MULTILINE)
    chunks = [c.strip() for c in chunks if c.strip()]

    if len(chunks) < 2:  # fallback: one variation per line
        chunks = [line.strip() for line in text.split("\n") if line.strip()]

    cleaned: list[str] = []
    for chunk in chunks:
        chunk = re.sub(r"^\d+[\.\)\:]?\s*", "", chunk).strip()
        chunk = chunk.strip('"').strip("'").strip()
        if chunk:
            cleaned.append(chunk)
    return cleaned[:nr_samples]


def generate_variations(
    source_text: str,
    modification_prompt: str,
    nr_samples: int,
    model_name: str,
    temperature: float,
    timeout: float,
) -> list[str]:
    """Generate *nr_samples* mutated versions of *source_text* via GenAI."""
    client = GenAIClient.get()

    system_prompt = (
        "You are a text-mutation engine for machine-learning robustness testing.\n"
        f"Given an original text and a modification instruction, produce exactly "
        f"{nr_samples} distinct variation(s).\n"
        f"Separate consecutive variations with a line containing exactly "
        f"{VARIATION_SEPARATOR}.\n"
        "Do not number the variations, do not add explanations, quotes or preambles. "
        "Output only the variation texts."
    )
    user_prompt = (
        f"Original text:\n{source_text}\n\n"
        f"Modification instruction:\n{modification_prompt}\n\n"
        f"Produce exactly {nr_samples} variation(s)."
    )

    response = client.simple_completion(
        model=model_name,
        prompt=user_prompt,
        temperature=temperature,
        system_prompt=system_prompt,
        timeout=timeout,
    )
    return _parse_variations(response, nr_samples)


# ─────────────────────────────────────────────────────────────────────────────
# Model container
# ─────────────────────────────────────────────────────────────────────────────
def start_model_container(run_id: str):
    """Start (or reuse) the local model container for *run_id*."""
    try:
        from streamlit_visualization.model_container_utils import get_model_container

        return get_model_container(run_id)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not spin up model container. {exc}")
        return None


def ensure_model(run_id: str):
    """Return a running model wrapper, starting the container on first use."""
    if st.session_state.get(SS_WRAPPER) is None:
        with st.spinner("Starting model container …"):
            st.session_state[SS_WRAPPER] = start_model_container(run_id)
    return st.session_state.get(SS_WRAPPER)


def predict_texts(run_id: str, texts: list[str]) -> tuple[list[str], list[float]] | None:
    """Predict labels/confidences for *texts*, or None if the model is down."""
    wrapper = ensure_model(run_id)
    if wrapper is None:
        return None
    try:
        result = wrapper.predict(
            list(texts),
            params={"return_logits": False, "return_activations": False, "batch_size": 128},
        )
        return (
            [str(p) for p in result["predictions"]],
            [float(p) for p in result["probabilities"]],
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Inference failed: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Chain state
# ─────────────────────────────────────────────────────────────────────────────
def chain() -> list[dict]:
    """Return the current mutation chain (list of step dicts)."""
    return st.session_state.setdefault(SS_CHAIN, [])


def reset_chain(text: str, prediction: str, confidence: float, origin: str) -> None:
    """Start a fresh chain rooted at *text*."""
    st.session_state[SS_CHAIN] = [
        {
            "label": "Original",
            "text": str(text or ""),
            "prediction": str(prediction or ""),
            "confidence": _safe_float(confidence),
            "mutation_to_next": None,
        }
    ]
    st.session_state[SS_CHAIN_ORIGIN] = origin
    st.session_state[SS_CANDIDATES] = None


def append_step(run_id: str, text: str, mutation_label: str, step_label: str) -> bool:
    """Score *text* and append it as a new chain step.

    Args:
        run_id: MLflow run id (used to obtain the model container).
        text: Mutated text of the new step.
        mutation_label: Operator/prompt description shown on the arrow.
        step_label: Card title for the new step.

    Returns:
        True on success.
    """
    steps = chain()
    if not steps:
        return False

    scored = predict_texts(run_id, [text])
    if scored is None:
        return False

    preds, probs = scored
    steps[-1]["mutation_to_next"] = mutation_label
    steps.append(
        {
            "label": step_label,
            "text": str(text),
            "prediction": preds[0],
            "confidence": probs[0],
            "mutation_to_next": None,
        }
    )
    st.session_state[SS_CANDIDATES] = None
    return True


def undo_step() -> None:
    """Remove the last step of the chain."""
    steps = chain()
    if len(steps) > 1:
        steps.pop()
        steps[-1]["mutation_to_next"] = None
        st.session_state[SS_CANDIDATES] = None


def tip_text() -> str:
    """Text of the last chain step (the current mutation parent)."""
    steps = chain()
    return steps[-1]["text"] if steps else ""


# ─────────────────────────────────────────────────────────────────────────────
# Chain rendering (Seed-Visualizer style)
# ─────────────────────────────────────────────────────────────────────────────
def _step_is_defect(step: dict, index: int, true_label: str) -> bool:
    """True when the step's prediction deviates from the ground-truth label."""
    pred = str(step.get("prediction") or "")
    if index == 0 or pred in ("", "—", "None", "nan"):
        return False
    return pred != str(true_label)


def render_confidence_trajectory(steps: list[dict]) -> None:
    """Render the per-step confidence line chart."""
    records = [
        {
            "step_idx": i,
            "step_label": f"Step {i} · {s['label']}",
            "confidence": s["confidence"],
        }
        for i, s in enumerate(steps)
        if not math.isnan(_safe_float(s.get("confidence")))
    ]
    if len(records) < 2:
        return

    st.markdown("##### Confidence Trajectory")
    values = [r["confidence"] for r in records]
    padding = max((max(values) - min(values)) * 0.25, 0.03)
    y_min, y_max = max(0.0, min(values) - padding), min(1.0, max(values) + padding)

    chart = (
        alt.Chart(pd.DataFrame(records))
        .mark_line(point=alt.OverlayMarkDef(size=80, filled=True), strokeWidth=2)
        .encode(
            x=alt.X("step_idx:O", axis=alt.Axis(title="", labelExpr="datum.label", labelAngle=0)),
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
        .properties(height=240)
    )
    st.altair_chart(chart, width="stretch")


def render_chain(steps: list[dict], true_label: str) -> None:
    """Render the whole mutation chain as diff cards with arrow connectors."""
    render_confidence_trajectory(steps)

    st.markdown("##### Step-by-Step Mutation Chain")

    for i, step in enumerate(steps):
        is_defect = _step_is_defect(step, i, true_label)

        # ── Arrow connector between consecutive steps ──────────────────── #
        if i > 0:
            prev = steps[i - 1]
            prev_conf = _safe_float(prev.get("confidence"))
            this_conf = _safe_float(step.get("confidence"))
            delta = (
                this_conf - prev_conf
                if not (math.isnan(this_conf) or math.isnan(prev_conf))
                else float("nan")
            )
            flipped = (
                step.get("prediction")
                and prev.get("prediction")
                and str(step["prediction"]) not in ("", "nan", "None")
                and str(prev["prediction"]) not in ("", "nan", "None")
                and str(step["prediction"]) != str(prev["prediction"])
            )

            if flipped:
                badge, bg_col, txt_col = "Label Flip 🔴", "#cc2222", "#fff"
            elif math.isnan(delta):
                badge, bg_col, txt_col = "Δ n/a", "#444", "#aaa"
            elif abs(delta) > 0.3:
                badge, bg_col, txt_col = f"High  Δ {delta:+.3f} 🟠", "#cc6600", "#fff"
            elif abs(delta) > 0.1:
                badge, bg_col, txt_col = f"Mid  Δ {delta:+.3f} 🟡", "#aa8800", "#000"
            else:
                badge, bg_col, txt_col = f"Low  Δ {delta:+.3f} 🟢", "#336633", "#fff"

            arrow_mut_html = build_mutation_operator_html(prev.get("mutation_to_next") or None)
            st.markdown(
                build_arrow_connector_html(arrow_mut_html, badge, bg_col, txt_col),
                unsafe_allow_html=True,
            )

        # ── Node card ──────────────────────────────────────────────────── #
        conf = _safe_float(step.get("confidence"))
        conf_str = f"{conf:.4f}" if not math.isnan(conf) else "n/a"
        pred = str(step.get("prediction") or "—")
        pred_color = (
            "#55dd55"
            if pred == str(true_label)
            else "#ff5555"
            if pred not in ("—", "", "None", "nan")
            else "#aaa"
        )

        css_id = f"ic{abs(hash((i, step['text'][:64]))) % 10_000_000:07d}"
        card_style = build_card_style(is_defect)
        hover_border, hover_glow = get_card_hover_styles(is_defect)
        ftr = build_card_footer(pred, pred_color, conf_str)
        card_label = f"{step['label']}{' · Defect ⚠' if is_defect else ''}"

        if i == 0:
            collapsed_html = _html.escape(step["text"]).replace("\n", "<br>")
            expanded_html = collapsed_html
            default_max_h = "none"
            is_expandable = False
        else:
            collapsed_html = _diff_html(steps[i - 1]["text"], step["text"], context=16)
            expanded_html = _diff_html(steps[i - 1]["text"], step["text"], context=10**9)
            default_max_h = "180px"
            is_expandable = collapsed_html != expanded_html or len(step["text"]) > 300

        hdr = build_card_header(i, card_label, css_id, is_expandable)

        if not is_expandable:
            html = build_static_card_html(
                css_id=css_id,
                hdr=hdr,
                content_html=collapsed_html,
                ftr=ftr,
                card_style=card_style,
                max_height=default_max_h,
                hover_border=hover_border,
                hover_glow=hover_glow,
            )
        elif collapsed_html != expanded_html:
            html = build_content_swap_card_html(
                css_id=css_id,
                card_style=card_style,
                hdr=hdr,
                collapsed_html=collapsed_html,
                expanded_html=expanded_html,
                ftr=ftr,
                default_max_h=default_max_h,
                hover_border=hover_border,
                hover_glow=hover_glow,
            )
        else:
            html = build_height_toggle_card_html(
                css_id=css_id,
                card_style=card_style,
                hdr=hdr,
                content_html=collapsed_html,
                ftr=ftr,
                default_max_h=default_max_h,
                hover_border=hover_border,
                hover_glow=hover_glow,
            )

        st.markdown(html, unsafe_allow_html=True)


def render_chain_metrics(steps: list[dict], true_label: str) -> None:
    """Render the summary metric row above the chain."""
    first_conf = _safe_float(steps[0].get("confidence"))
    last_conf = _safe_float(steps[-1].get("confidence"))
    delta = (
        last_conf - first_conf
        if not (math.isnan(first_conf) or math.isnan(last_conf))
        else float("nan")
    )
    flipped = any(_step_is_defect(s, i, true_label) for i, s in enumerate(steps))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mutations applied", len(steps) - 1)
    c2.metric("Current prediction", str(steps[-1].get("prediction") or "—"))
    c3.metric(
        "Confidence",
        "n/a" if math.isnan(last_conf) else f"{last_conf:.4f}",
        None if math.isnan(delta) else f"{delta:+.4f}",
    )
    c4.metric("Label flip", "✅ yes" if flipped else "— no")


# ─────────────────────────────────────────────────────────────────────────────
# Candidate handling
# ─────────────────────────────────────────────────────────────────────────────
def score_candidates(run_id: str, candidates: list[str]) -> list[dict]:
    """Score a batch of candidate texts and return enriched records."""
    scored = predict_texts(run_id, candidates)
    if scored is None:
        return [{"text": t, "prediction": None, "confidence": float("nan")} for t in candidates]
    preds, probs = scored
    return [
        {"text": t, "prediction": p, "confidence": c} for t, p, c in zip(candidates, preds, probs)
    ]


def render_candidates(
    run_id: str, records: list[dict], true_label: str, mutation_label: str
) -> None:
    """Render candidate cards with diff, prediction and an append button."""
    parent = tip_text()
    st.markdown("##### Candidates")

    for idx, rec in enumerate(records):
        pred = str(rec.get("prediction") or "—")
        conf = _safe_float(rec.get("confidence"))
        is_flip = pred not in ("—", "", "None", "nan") and pred != str(true_label)

        col_text, col_meta = st.columns([0.78, 0.22])
        with col_text:
            edited = st.text_area(
                f"Candidate {idx + 1}",
                value=rec["text"],
                key=f"cand_text_{idx}",
                height=calculate_text_area_height(rec["text"], min_height=180, max_height=450),
            )
            rec["text"] = edited or ""
            with st.expander("Diff vs. current chain tip", expanded=False):
                st.markdown(_diff_html(parent, rec["text"], context=16), unsafe_allow_html=True)

        with col_meta:
            if is_flip:
                st.success("Label changed!")
            elif pred in ("—", "", "None", "nan"):
                st.info("Not scored")
            else:
                st.error("Same label")
            st.table(
                pd.DataFrame(
                    {
                        "Property": ["Label", "Confidence"],
                        "Value": [pred, "n/a" if math.isnan(conf) else f"{conf:.4f}"],
                    }
                ).set_index("Property")
            )
            if st.button("➕ Append to chain", key=f"append_cand_{idx}", width="stretch"):
                if append_step(run_id, rec["text"], mutation_label, "LLM Mutation"):
                    st.rerun()
        st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar: GenAI connection
# ─────────────────────────────────────────────────────────────────────────────
def _init_connection_state() -> None:
    """Populate the connection-related session-state defaults."""
    # Credentials must be entered explicitly in the dashboard. In particular,
    # do not copy API_KEY from the server environment into a browser widget.
    st.session_state.setdefault(SS_API_KEY, "")
    st.session_state.setdefault(SS_BASE_URL, "")
    st.session_state.setdefault(SS_AUTH_OK, GenAIClient.is_initialized())
    st.session_state.setdefault(SS_AUTH_ERR, None)
    st.session_state.setdefault(SS_MODEL, DEFAULT_MODEL)
    st.session_state.setdefault(SS_TIMEOUT, DEFAULT_TIMEOUT)
    # The form remains available until the user explicitly connects.
    st.session_state.setdefault(
        SS_SHOW_FORM, not (st.session_state[SS_AUTH_OK] or st.session_state[SS_API_KEY])
    )


def _apply_connection(api_key: str, base_url: str, timeout: float, *, silent: bool) -> bool:
    """Try to connect and update the session state accordingly.

    Args:
        api_key: Plain API key.
        base_url: Endpoint base URL.
        timeout: Request timeout in seconds.
        silent: True for the implicit auto-connect attempt (no error banner
            is kept visible, the form simply stays/reappears).

    Returns:
        True if the connection succeeded.
    """
    ok = connect_genai(api_key, base_url, timeout)
    st.session_state[SS_AUTH_OK] = ok
    if ok:
        st.session_state[SS_MODEL_LIST] = list_models()
        st.session_state[SS_SHOW_FORM] = False
        _queue_toast("GenAI connected." if not silent else "GenAI connected automatically.", "🔥")
    else:
        st.session_state[SS_SHOW_FORM] = True
        if not silent:
            _queue_toast("GenAI connection failed.", "🚨")
    return ok


def _render_connection_form() -> None:
    """Render the credentials form (only when a connection is needed)."""
    st.sidebar.header("GenAI Connection")

    with st.sidebar.form("genai_connect_form"):
        api_key = st.text_input(
            "API key",
            value=st.session_state[SS_API_KEY],
            type="password",
            help="Enter the API key for the OpenAI-compatible endpoint.",
        )
        base_url = st.text_input(
            "Base URL",
            value=st.session_state[SS_BASE_URL],
            placeholder="https://api.openai.com/v1",
            help="Required. Base URL of the OpenAI-compatible endpoint.",
        )
        connect = st.form_submit_button("Connect", type="primary", width="stretch")

    if connect:
        st.session_state[SS_API_KEY] = api_key
        st.session_state[SS_BASE_URL] = base_url
        with st.sidebar:
            with st.spinner("Verifying credentials …"):
                _apply_connection(
                    api_key, base_url, float(st.session_state[SS_TIMEOUT]), silent=False
                )
        st.rerun()

    if not st.session_state[SS_AUTH_OK]:
        st.sidebar.warning("Not connected — LLM mode disabled.")
        if st.session_state.get(SS_AUTH_ERR):
            st.sidebar.caption(f"Error: {st.session_state[SS_AUTH_ERR]}")

    if st.session_state[SS_AUTH_OK]:
        # User opened the form voluntarily while already connected.
        if st.sidebar.button("✖ Close connection settings", width="stretch"):
            st.session_state[SS_SHOW_FORM] = False
            st.rerun()


def render_sidebar() -> dict:
    """Render the GenAI sidebar (connection + LLM settings).

    The connection form is hidden once a connection is established; success is
    reported through a fading toast instead of a permanent banner.

    Returns:
        The current LLM settings (model, temperature, timeout).
    """
    _init_connection_state()
    _flush_toast()

    if st.session_state[SS_SHOW_FORM] or not st.session_state[SS_AUTH_OK]:
        _render_connection_form()

    models = st.session_state.get(SS_MODEL_LIST) or [DEFAULT_MODEL]
    if st.session_state[SS_MODEL] not in models:
        models = [st.session_state[SS_MODEL], *models]

    st.sidebar.subheader("LLM settings")
    model_name = st.sidebar.selectbox("Model", models, key=SS_MODEL)
    temperature = st.sidebar.slider("Temperature", 0.0, 2.0, 0.6, 0.05)
    timeout = st.sidebar.number_input(
        "Request timeout (s)",
        min_value=5.0,
        max_value=600.0,
        step=5.0,
        key=SS_TIMEOUT,
        help="Applies to generation requests and to new connection attempts.",
    )

    if st.session_state[SS_AUTH_OK] and not st.session_state[SS_SHOW_FORM]:
        endpoint = st.session_state.get(SS_BASE_URL, "")
        st.sidebar.caption(f"🔗 {endpoint} · key {_mask_key(st.session_state[SS_API_KEY])}")
        if st.sidebar.button("🔌 Change connection", width="stretch"):
            st.session_state[SS_SHOW_FORM] = True
            st.rerun()

    st.sidebar.divider()
    if st.sidebar.button("♻️ Restart model container", width="stretch"):
        st.session_state[SS_WRAPPER] = None
        st.rerun()

    return {"model": model_name, "temperature": temperature, "timeout": float(timeout)}


# ─────────────────────────────────────────────────────────────────────────────
# Workbench tabs
# ─────────────────────────────────────────────────────────────────────────────
def render_llm_tab(run_id: str, true_label: str, llm_cfg: dict) -> None:
    """Render the LLM-driven mutation workbench."""
    if not st.session_state.get(SS_AUTH_OK):
        st.info("Connect to a GenAI endpoint in the sidebar to enable LLM mutations.")
        return

    st.caption("Mutations are always applied to the **last step** of the chain.")
    prompt = st.text_area(
        "Modification instruction sent to the LLM",
        value=st.session_state.get("llm_prompt", "Add subtle typos without changing the meaning."),
        key="llm_prompt",
        height=110,
    )

    nr_samples = st.number_input("Variations", min_value=1, max_value=10, value=3)

    generate = st.button("✨ Generate candidates", type="primary", width="stretch")

    if generate:
        with st.spinner("Requesting variations from GenAI …"):
            try:
                variations = generate_variations(
                    source_text=tip_text(),
                    modification_prompt=prompt,
                    nr_samples=int(nr_samples),
                    model_name=llm_cfg["model"],
                    temperature=llm_cfg["temperature"],
                    timeout=llm_cfg["timeout"],
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Generation failed: {exc}")
                variations = []
        if variations:
            if len(variations) != nr_samples:
                st.warning(
                    f"Model returned {len(variations)} of {nr_samples} requested variations."
                )
            with st.spinner("Scoring candidates …"):
                st.session_state[SS_CANDIDATES] = score_candidates(run_id, variations)
            st.rerun()

    records = st.session_state.get(SS_CANDIDATES)
    if records:
        render_candidates(run_id, records, true_label, f"LLM-{llm_cfg['model']}")


def render_manual_tab(run_id: str, true_label: str) -> None:
    """Render the manual mutation workbench."""
    st.caption(
        "Edit the current chain tip by hand. The applied edit becomes a new chain step "
        "and is diffed and scored exactly like an LLM mutation."
    )

    parent = tip_text()
    edited = st.text_area(
        "Manually modified text",
        value=st.session_state.get("manual_text", parent),
        key="manual_text",
        height=calculate_text_area_height(parent, min_height=160),
    )
    label = st.text_input(
        "Mutation label (shown on the arrow)",
        value="Manual-Edit",
        key="manual_label",
    )

    with st.expander("Diff vs. current chain tip", expanded=True):
        st.markdown(_diff_html(parent, edited or "", context=16), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    if c1.button("➕ Apply as new step", type="primary", width="stretch"):
        if not (edited or "").strip():
            st.warning("Text is empty.")
        elif (edited or "").strip() == parent.strip():
            st.warning("Text is identical to the current chain tip.")
        elif append_step(run_id, edited, label or "Manual-Edit", "Manual Mutation"):
            st.session_state.pop("manual_text", None)
            st.rerun()
    if c2.button("↺ Reload tip into editor", width="stretch"):
        st.session_state["manual_text"] = parent
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    """Render the Inference page."""
    store = get_global_store()
    st.session_state["error_variable_name"] = store.get("error_variable_name")
    var_name = st.session_state["error_variable_name"] or "Error Candidate"

    st.title("🧪 Inference & Mutation Chaining")
    st.markdown(
        f"Take a {var_name.lower()}, apply **chained** mutations — generated by an LLM or "
        "written by hand — and watch how the deployed model's prediction and confidence "
        "evolve step by step."
    )

    llm_cfg = render_sidebar()

    run_id = _resolve_run_id()
    if not run_id:
        st.error("Please select a run in the Overview page.")
        st.stop()

    shared = get_run_data_cached(run_id)
    test_df = st.session_state.get("error_df")
    if test_df is None or getattr(test_df, "empty", True):
        test_df = shared.get("error_df")
        st.session_state["error_df"] = test_df

    if test_df is None or test_df.empty:
        st.warning("No potential defects found in this campaign.")
        st.stop()

    st.divider()

    # ── Seed / chain root selection ─────────────────────────────────────── #
    sel_col, src_col, btn_col = st.columns([0.5, 0.28, 0.22])
    with sel_col:
        selected_idx = st.selectbox(
            f"Select a {var_name.lower()} to analyse:",
            test_df.index.tolist(),
            format_func=lambda i: f"{i} | {str(test_df.loc[i, 'Original_Text'])[:150]}",
            key="inference_seed",
        )
    with src_col:
        start_from = st.selectbox("Start chain from", list(START_FROM_OPTIONS), key="start_from")
    with btn_col:
        st.write("")
        start_clicked = st.button("🔄 (Re)start chain", type="primary", width="stretch")

    seed = test_df.loc[selected_idx]
    true_label = str(seed.get("Label", ""))

    custom_text = ""
    if START_FROM_OPTIONS[start_from] is None:
        custom_text = st.text_area(
            "Custom start text", value=str(seed.get("Original_Text", "") or ""), height=140
        )

    origin_key = f"{selected_idx}::{start_from}"
    if start_clicked or st.session_state.get(SS_CHAIN_ORIGIN) != origin_key or not chain():
        column = START_FROM_OPTIONS[start_from]
        if column is None:
            text = custom_text
            prediction, confidence = "", float("nan")
        else:
            text = str(seed.get(column, "") or "")
            prediction = {
                "Original_Text": str(seed.get("Label", "")),
                "Mutated_From": str(seed.get("Last_Prediction", "")),
                "Current_Text": str(seed.get("Current_Prediction", "")),
            }[column]
            confidence = {
                "Original_Text": seed.get("Original_Prediction_Prob"),
                "Mutated_From": seed.get("Last_Prediction_Prob"),
                "Current_Text": seed.get("Current_Prediction_Prob"),
            }[column]
        reset_chain(text, prediction, confidence, origin_key)

    steps = chain()
    if not steps or not steps[0]["text"].strip():
        st.warning("The selected start text is empty. Choose a different source.")
        st.stop()

    # Score the root if the corpus had no stored confidence.
    if math.isnan(_safe_float(steps[0].get("confidence"))) and st.button("Score start text"):
        scored = predict_texts(run_id, [steps[0]["text"]])
        if scored is not None:
            steps[0]["prediction"], steps[0]["confidence"] = scored[0][0], scored[1][0]
            st.rerun()

    # ── Chain panel ─────────────────────────────────────────────────────── #
    st.divider()
    st.subheader("Mutation Chain")
    render_chain_metrics(steps, true_label)

    c_undo, c_reset, c_export, _ = st.columns([0.2, 0.2, 0.2, 0.4])
    if c_undo.button("↩ Undo last step", width="stretch", disabled=len(steps) < 2):
        undo_step()
        st.rerun()
    if c_reset.button("🗑 Clear chain", width="stretch", disabled=len(steps) < 2):
        root = steps[0]
        reset_chain(root["text"], root["prediction"], root["confidence"], origin_key)
        st.rerun()
    c_export.download_button(
        "⬇ Export chain",
        data=json.dumps(
            {
                "run_id": run_id,
                "seed_index": int(selected_idx),
                "label": true_label,
                "steps": steps,
            },
            indent=2,
            ensure_ascii=False,
        ),
        file_name=f"mutation_chain_{selected_idx}.json",
        mime="application/json",
        width="stretch",
    )

    render_chain(steps, true_label)

    # ── Workbench ───────────────────────────────────────────────────────── #
    st.divider()
    st.subheader("Mutation Workbench")

    mode = render_workbench_selector()
    if mode == MODE_MANUAL:
        render_manual_tab(run_id, true_label)
    else:
        render_llm_tab(run_id, true_label, llm_cfg)


if __name__ == "__main__":
    main()
else:
    main()
