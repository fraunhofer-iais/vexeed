"""
HTML / CSS / JS template builders for the Seed Viewer page.

Every function in this module returns a plain HTML string ready for
rendering via st.html or st.markdown(unsafe_allow_html=True).

SHAP section note
------------------
Token contributions are computed with **per-class attribution**: for the
class being explained (``class_name``), each token's SHAP value is how much
it raises (positive) or lowers (negative) *that class's own logit*. The
predicted class and its confidence are computed once, independently, as
``argmax_k logit_k`` / ``softmax(logits)[argmax]`` over *all* available
output classes. This replaces an earlier "1-vs-1 margin against an
arbitrarily chosen rival class" framing, which was only meaningful for
exactly two output classes.
"""

from __future__ import annotations

import html as _html
import json
import uuid

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

COLOR_TOWARD = "#ff6b6b"  # raises the explained class's logit
COLOR_AWAY = "#00d2d3"  # lowers the explained class's logit

# Back-compat aliases: earlier revisions framed everything as a binary
# POSITIVE-vs-NEGATIVE margin. Per-class attribution no longer has a global
# "positive class", but call sites that still import these names keep working.
COLOR_POSITIVE = COLOR_TOWARD
COLOR_NEGATIVE = COLOR_AWAY

FONT_STACK = (
    '"Source Sans Pro", -apple-system, BlinkMacSystemFont, '
    '"Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
)


def _hex_to_rgb_tuple(hex_color: str) -> str:
    """Convert a "#rrggbb" hex colour into an "r, g, b" string for rgba()."""
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"{r}, {g}, {b}"


_RGB_TOWARD = _hex_to_rgb_tuple(COLOR_TOWARD)
_RGB_AWAY = _hex_to_rgb_tuple(COLOR_AWAY)


# ─────────────────────────────────────────────────────────────────────────────
# Private Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _softmax(x) -> np.ndarray:
    """Numerically stable softmax over a 1-D array of logits."""
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max())
    return e / e.sum()


def _output_names(shap_values) -> list:
    """Return the list of output class keys for a SHAP Explanation.

    Falls back to positional integer indices ``[0, 1, ..., K-1]`` when the
    Explanation carries no ``output_names`` (e.g. raw multi-output arrays).
    """
    names = list(getattr(shap_values, "output_names", []) or [])
    if names:
        return names
    n = int(np.asarray(shap_values.values).shape[-1])
    return list(range(n))


def _base_for(shap_values, class_key, names: list) -> float:
    """Base (expected) logit for a single output class."""
    try:
        bv = getattr(shap_values, "base_values", None)
        if bv is None:
            return 0.0
        if not isinstance(bv, np.ndarray):
            bv = np.asarray(bv, dtype=float)
        if bv.ndim == 0:
            return float(bv)
        idx = names.index(class_key) if class_key in names else 0
        if bv.ndim == 1:
            return float(bv[idx]) if bv.size > 1 else float(bv[0])
        return float(bv[0, idx])
    except Exception:
        return 0.0


def _class_parts(shap_values, class_key, names: list | None = None):
    """(base, per_token_values, net, logit) for one output class.

    ``class_key`` may be a class name/label (as accepted by SHAP's
    ``Explanation.__getitem__``) or a positional index. ``names`` is only
    used to locate the matching base value and defaults to
    ``_output_names(shap_values)`` when omitted.
    """
    names = names if names is not None else _output_names(shap_values)
    vals = np.asarray(shap_values[0, :, class_key].values, dtype=float)
    base = _base_for(shap_values, class_key, names)
    net = float(vals.sum())
    return base, vals, net, base + net


def _all_class_parts(shap_values, names: list) -> dict:
    """Return ``{class_key: (base, per_token_values, net, logit)}`` for every class."""
    return {n: _class_parts(shap_values, n, names) for n in names}


def _escape(text) -> str:
    """HTML-escape a value (coerced to ``str`` first)."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _clean_token_for_text(token: str, is_first_in_bundle: bool, is_first_overall: bool) -> str:
    """Clean token for inline text display, preserving spacing logic."""
    display_token = token
    add_space_before = False

    if token.startswith("▁") or token.startswith("Ġ"):  # SentencePiece
        display_token = token[1:]
        add_space_before = not is_first_overall
    elif token.startswith("##"):  # BERT
        display_token = token[2:]
        add_space_before = False

    if add_space_before and is_first_in_bundle:
        return " " + display_token
    return display_token


def _get_color_for_value(value: float, max_abs: float) -> tuple[str, str]:
    """
    Get background and text colour for one token's per-class SHAP value.

    ``value > 0`` means the token *raises* the explained class's logit
    (rendered with ``COLOR_TOWARD``); ``value < 0`` means it *lowers* it
    (rendered with ``COLOR_AWAY``).

    Uses softer power scaling — ensures some colour for all non-trivial
    values while keeping intense values readable (not too bright).

    Returns:
        (bg_color, text_color)
    """
    if max_abs < 1e-10:
        return "transparent", "#c8c8c8"

    normalized = value / max_abs
    abs_norm = abs(normalized)

    # Apply softer power scaling (1.5 instead of 2.0)
    scaled = abs_norm**1.5

    # Threshold: below 2% of max gets no color
    if abs_norm < 0.02:
        return "transparent", "#c8c8c8"

    # Scale opacity: minimum 0.12, maximum 0.70
    opacity = 0.12 + scaled * 0.58
    opacity = min(opacity, 0.70)

    if normalized > 0:
        text_color = "#fff" if opacity < 0.45 else "#ffe0e0"
        return f"rgba({_RGB_TOWARD}, {opacity})", text_color
    else:
        text_color = "#e0ffff"
        return f"rgba({_RGB_AWAY}, {opacity})", text_color


# ─────────────────────────────────────────────────────────────────────────────
# Diff HTML
# ─────────────────────────────────────────────────────────────────────────────

_DIFF_REMOVED_TEMPLATE = (
    '<span style="background:rgba(180,0,0,0.35);color:#ffaaaa;'
    'text-decoration:line-through;padding:0 3px;border-radius:3px;">'
    "{tokens}</span>"
)

_DIFF_INSERTED_TEMPLATE = (
    '<span style="background:rgba(0,150,0,0.35);color:#aaffaa;'
    'padding:0 3px;border-radius:3px;{margin}">'
    "{tokens}</span>"
)

_DIFF_COLLAPSED_TEMPLATE = (
    '<span style="color:#555;font-style:italic;"> …({count} unchanged)… </span>'
)


def build_diff_html(
    ops: list,
    old_toks: list[str],
    new_toks: list[str],
    context: int = 16,
) -> str:
    """
    Build a word-level inline diff HTML from SequenceMatcher opcodes.

    Removed tokens are rendered in red with strikethrough; inserted tokens
    in green. Equal runs longer than 2 × context tokens are collapsed
    into a grey placeholder.

    Args:
        ops: Output of difflib.SequenceMatcher.get_opcodes().
        old_toks: Tokenized old text.
        new_toks: Tokenized new text.
        context: Number of context tokens to keep on each side of a change.

    Returns:
        HTML string.
    """
    parts: list[str] = []

    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            toks = new_toks[j1:j2]
            n = len(toks)
            if n <= context * 2:
                parts.append(_html.escape(" ".join(toks)))
            else:
                parts.append(_html.escape(" ".join(toks[:context])))
                parts.append(_DIFF_COLLAPSED_TEMPLATE.format(count=n - context * 2))
                parts.append(_html.escape(" ".join(toks[-context:])))
        elif tag in ("replace", "delete"):
            parts.append(
                _DIFF_REMOVED_TEMPLATE.format(tokens=_html.escape(" ".join(old_toks[i1:i2])))
            )
            if tag == "replace":
                parts.append(
                    _DIFF_INSERTED_TEMPLATE.format(
                        tokens=_html.escape(" ".join(new_toks[j1:j2])),
                        margin="margin-left:2px;",
                    )
                )
        else:  # insert
            parts.append(
                _DIFF_INSERTED_TEMPLATE.format(
                    tokens=_html.escape(" ".join(new_toks[j1:j2])),
                    margin="",
                )
            )

    return " ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# SHAP Visualization
# ─────────────────────────────────────────────────────────────────────────────


def bundle_consecutive_tokens(tokens: list, values: list, tolerance: float = 1e-6) -> list:
    """
    Bundle consecutive tokens that share the same SHAP value.

    Strips subword prefixes (▁, Ġ, ##) to reconstruct readable surface
    forms and inserts word-boundary spaces correctly.

    Returns:
        list of tuples: (combined_display_text, single_shap_value,
        sum_shap_value, token_count, bundle_id)
    """
    if len(tokens) == 0:
        return []

    bundles = []
    current_tokens: list = []
    current_value = None
    first_token_idx = 0
    bundle_id = 0

    for idx, (token, value) in enumerate(zip(tokens, values)):
        if not token or (isinstance(token, str) and not token.strip()):
            continue

        if current_value is None:
            current_tokens = [token]
            current_value = value
            first_token_idx = idx
        elif abs(value - current_value) < tolerance:
            current_tokens.append(token)
        else:
            if current_tokens:
                combined_text = ""
                for i, t in enumerate(current_tokens):
                    is_first_in_bundle = i == 0
                    is_first_overall = first_token_idx == 0 and i == 0
                    combined_text += _clean_token_for_text(t, is_first_in_bundle, is_first_overall)
                sum_value = current_value * len(current_tokens)
                bundles.append(
                    (combined_text, current_value, sum_value, len(current_tokens), bundle_id)
                )
                bundle_id += 1

            current_tokens = [token]
            current_value = value
            first_token_idx = idx

    if current_tokens:
        combined_text = ""
        for i, t in enumerate(current_tokens):
            is_first_in_bundle = i == 0
            is_first_overall = first_token_idx == 0 and i == 0
            combined_text += _clean_token_for_text(t, is_first_in_bundle, is_first_overall)
        sum_value = current_value * len(current_tokens)
        bundles.append((combined_text, current_value, sum_value, len(current_tokens), bundle_id))

    return bundles


def _build_info_tooltip(
    unique_id: str,
    class_name,
    names: list,
    logits: np.ndarray,
    probs: np.ndarray,
    pred_i: int,
    confidence: float,
    predicted_class,
    prediction_color: str,
) -> str:
    """Info icon with a CSS-only hover tooltip explaining how the winner is decided.

    Generalised for any number of output classes K:
      * each class k has its own logit ``logit_k = base_k + sum_t phi_k(t)``,
        built entirely from that class's own token effects;
      * all K logits are passed through softmax to get probabilities that sum to 1;
      * the predicted class is simply ``argmax_k logit_k`` (equivalently the
        highest softmax probability) — there is no fixed 0 / 0.5 threshold;
      * confidence is the softmax probability of the winning class.

    The word attributions shown in the panel below always refer to
    ``class_name``'s own logit (raise vs. lower). A token can move several
    classes' logits at once, by different amounts — those are independent
    numbers not shown here.

    All selectors are prefixed with ``#shap-container-<uid>`` so they outrank the
    page shell's ``#container * { margin:0; padding:0 }`` reset (1,1,0 vs 1,0,0).
    """
    n_classes = len(names)
    sel_i = names.index(class_name) if class_name in names else -1
    sel_logit = float(logits[sel_i]) if sel_i >= 0 else float("nan")
    sel_prob = float(probs[sel_i]) if sel_i >= 0 else float("nan")
    is_selected_winner = str(predicted_class) == str(class_name)

    css = """
    <style>
    CID .shap-info-UID { position: relative; display: inline-flex; align-items: center;
        justify-content: center; width: 16px; height: 16px; margin-left: 6px;
        border: 1px solid #777; border-radius: 50%; color: #aaa; font-size: 12px;
        font-weight: 700; font-style: normal; cursor: help; vertical-align: middle;
        text-transform: none; letter-spacing: 0; line-height: 1; user-select: none; }
    CID .shap-info-UID:hover { border-color: #ccc; color: #fff; }
    CID .shap-info-UID .tip-UID { visibility: hidden; opacity: 0;
        transition: opacity .12s ease-in; position: absolute; top: 150%; left: -8px;
        z-index: 10001; width: 390px; background: #16181c; border: 1px solid #3d4148;
        border-radius: 7px; padding: 13px 15px; box-shadow: 0 6px 20px rgba(0,0,0,.6);
        text-align: left; text-transform: none; letter-spacing: 0; font-weight: 400;
        color: #c5c9ce; font-size: 13px; line-height: 1.6; cursor: default; }
    CID .shap-info-UID:hover .tip-UID { visibility: visible; opacity: 1; }
    CID .tip-UID .ttl { display: block; color: #f0f0f0; font-size: 14px;
        font-weight: 700; margin-bottom: 4px; }
    CID .tip-UID .step { display: block; color: #6f757d; font-size: 11px;
        text-transform: uppercase; letter-spacing: .6px; margin: 10px 0 3px; }
    CID .tip-UID .p { display: block; margin: 2px 0; }
    CID .tip-UID .r { display: flex; justify-content: space-between; gap: 12px;
        padding: 2px 0; }
    CID .tip-UID .k { color: #8e949c; }
    CID .tip-UID .v { color: #ececec; font-weight: 600; white-space: nowrap;
        font-variant-numeric: tabular-nums; }
    CID .tip-UID .eq { display: block; background: rgba(255,255,255,.06);
        border-left: 2px solid #4a4f57; border-radius: 3px; padding: 6px 9px;
        margin: 4px 0; color: #d9d9d9; font-size: 12px;
        font-variant-numeric: tabular-nums; }
    CID .tip-UID .warn { display: block; border-top: 1px solid #303338; margin-top: 10px;
        padding-top: 8px; color: #9aa0a7; font-size: 12px; }
    CID .tip-UID b { color: #f0f0f0; }
    </style>
    """.replace("CID", f"#shap-container-{unique_id}").replace("UID", unique_id)

    winner_note = (
        "and matches the class explained below."
        if is_selected_winner
        else f"— note this differs from the explained class ({_escape(class_name)})."
    )

    body = f"""
    <span class="shap-info-{unique_id}">i
      <span class="tip-{unique_id}">

        <span class="ttl">How the winner is decided</span>
        <span class="p">The model computes one <b>logit</b> for each of the {n_classes}
        classes, then keeps whichever one is highest. There is no fixed 0 / 0.5
        cut-off.</span>

        <span class="step">Step 1 &middot; One logit per class</span>
        <span class="p">Each class's logit is built independently: a base value plus
        that class's own word effects. Different classes do <b>not</b> share the same
        word numbers &mdash; a word can move several classes' logits at once, by
        different (even opposite) amounts.</span>
        <span class="r"><span class="k">Logit for {_escape(class_name)}</span>
            <span class="v">{sel_logit:.4f}</span></span>

        <span class="step">Step 2 &middot; Softmax &rarr; probabilities</span>
        <span class="p">All {n_classes} logits are passed through softmax, producing
        probabilities that sum to 1.</span>
        <span class="eq">P({_escape(class_name)}) = {sel_prob * 100:.1f}%</span>

        <span class="step">Step 3 &middot; Highest logit wins</span>
        <span class="p"><b style="color:{prediction_color};">{_escape(predicted_class)}</b>
        has the highest logit ({float(logits[pred_i]):.4f}) among all classes, so it
        wins {winner_note}</span>

        <span class="step">Step 4 &middot; Confidence</span>
        <span class="p">Confidence is simply the softmax probability of the winning
        class:</span>
        <span class="eq">confidence = {confidence * 100:.1f}%</span>

        <span class="warn">Reading the rows below: every word there is scored by how
        much it moves <b>{_escape(class_name)}'s own logit</b> &mdash; raising it (red)
        or lowering it (cyan). This is independent of what that word does to any other
        class's logit, and independent of which class actually wins.</span>

      </span>
    </span>
    """
    return css + body


def _build_class_table(
    names: list, logits: np.ndarray, probs: np.ndarray, pred_i: int, selected, unique_id: str
) -> str:
    """K-class-safe logits / softmax-probability table.

    Replaces the old two-logit "margin" box. Highlights the predicted
    (winner) row and marks the row currently being explained (``selected``)
    so both stay visible even when they differ.
    """
    rows = []
    order = np.argsort(-np.asarray(logits, dtype=float))
    for k in order:
        k = int(k)
        name = str(names[k])
        is_pred = k == int(pred_i)
        is_sel = name == str(selected)
        color = COLOR_TOWARD if is_pred else "#8a8a8a"

        marks = ""
        if is_pred:
            marks += (
                f'<span style="margin-left:8px;padding:1px 7px;border:1px solid {COLOR_TOWARD};'
                f'background:{COLOR_TOWARD}22;border-radius:4px;font-size:11px;color:{COLOR_TOWARD};">'
                "winner</span>"
            )
        if is_sel:
            marks += (
                '<span style="margin-left:8px;padding:1px 7px;border:1px solid #c8c8c8;'
                'background:rgba(255,255,255,0.08);border-radius:4px;font-size:11px;color:#c8c8c8;">'
                "explained</span>"
            )

        rows.append(
            f"""
        <div style="display:flex;align-items:center;gap:10px;padding:4px 0;flex-wrap:wrap;">
            <span style="min-width:130px;font-size:13px;color:{color};font-weight:600;">{_escape(name)}</span>
            <span style="min-width:80px;font-size:15px;color:{color};
                        font-variant-numeric:tabular-nums;">{float(logits[k]):.4f}</span>
            <div style="flex:1;max-width:220px;height:9px;background:#1a1a1a;border-radius:3px;">
                <div style="width:{float(probs[k]) * 100:.1f}%;height:100%;background:{color};border-radius:3px;"></div>
            </div>
            <span style="min-width:56px;text-align:right;font-size:13px;color:#bbb;">{float(probs[k]) * 100:.1f}%</span>
            {marks}
        </div>
        """
        )

    return (
        '<div style="background:rgba(0,0,0,0.2);border-radius:6px;padding:12px 14px;">'
        '<div style="font-size:12px;color:#6d6d6d;text-transform:uppercase;letter-spacing:.5px;'
        'margin-bottom:8px;">Logits per class \u2014 highest wins (softmax \u2192 confidence)</div>'
        + "".join(rows)
        + "</div>"
    )


def _build_summary_html(
    num_tokens: int,
    class_name,
    names: list,
    logits: np.ndarray,
    probs: np.ndarray,
    pred_i: int,
    class_base: float,
    class_net: float,
    class_logit: float,
    pos_sum: float,
    neg_sum: float,
    net: float,
    predicted_class,
    prediction_color: str,
    confidence: float,
    top_k: int,
    unique_id: str,
) -> str:
    """Plain-language decision panel built on **per-class attribution**.

    Every number here belongs to a single, well-defined quantity:

    1. Class table (top box): one logit + softmax probability per class,
       with the predicted (winner) and explained (``class_name``) rows
       marked. Valid for any number of classes K.
    2. Ledger box (bottom box): ``base(class_name) + effect of all words =
       logit(class_name)``, where the effect is split into ``pos_sum``
       (words that raise ``class_name``'s logit) and ``neg_sum`` (words
       that lower it).

    Guaranteed identities:
        logit_k      = base_k + sum_t phi_k(t)      for every class k
        class_logit  = class_base + class_net
                     = class_base + pos_sum + neg_sum
        prediction   = argmax_k logit_k
        confidence   = softmax(logits)[prediction]
    """
    is_winner = str(predicted_class) == str(class_name)
    net_color = COLOR_TOWARD if net >= 0 else COLOR_AWAY
    class_color = COLOR_TOWARD if is_winner else "#c8c8c8"

    max_side = max(abs(pos_sum), abs(neg_sum), 1e-10)
    pos_w = abs(pos_sum) / max_side * 100
    neg_w = abs(neg_sum) / max_side * 100

    info_icon = _build_info_tooltip(
        unique_id=unique_id,
        class_name=class_name,
        names=names,
        logits=logits,
        probs=probs,
        pred_i=pred_i,
        confidence=confidence,
        predicted_class=predicted_class,
        prediction_color=prediction_color,
    )

    class_table_html = _build_class_table(names, logits, probs, pred_i, class_name, unique_id)

    def _effect_bar(label: str, value: float, bar_w: float, bar_color: str) -> str:
        sign = "+" if value >= 0 else "\u2212"
        return f"""
        <div style="display:flex;align-items:center;gap:11px;padding:4px 0;">
            <span style="min-width:230px;font-size:13px;color:#a8a8a8;">{label}</span>
            <div style="flex:1;height:10px;background:#1a1a1a;border-radius:3px;overflow:hidden;">
                <div style="width:{bar_w}%;height:100%;background:{bar_color};"></div>
            </div>
            <span style="min-width:95px;text-align:right;font-size:15px;color:#e0e0e0;font-weight:500;">
                {sign}{abs(value):.4f}
            </span>
        </div>
        """

    ledger_html = f"""
    <div style="background: rgba(0,0,0,0.2); border-radius: 6px; padding: 14px; margin-bottom: 11px;">
        <div style="font-size: 12px; color: #6d6d6d; text-transform: uppercase; letter-spacing: .5px;
                    margin-bottom: 12px;">How the text shaped {_escape(class_name)}'s logit</div>

        <div style="display: flex; align-items: center; justify-content: center; gap: 10px; flex-wrap: wrap;">
            <div style="text-align: center;">
                <div style="font-size: 12px; color: #6d6d6d; margin-bottom: 2px;">Base, before reading the text</div>
                <div style="font-size: 18px; color: #c8c8c8; font-weight: 600;">{
        class_base:+.4f}</div>
                <div style="font-size: 11px; color: #5f5f5f; margin-top: 3px;">base({
        _escape(class_name)
    })</div>
            </div>
            <span style="font-size: 20px; color: #666;">+</span>
            <div style="text-align: center;">
                <div style="font-size: 12px; color: #6d6d6d; margin-bottom: 2px;">Effect of all words</div>
                <div style="font-size: 18px; color: {net_color}; font-weight: 600;">{net:+.4f}</div>
                <div style="font-size: 11px; color: #5f5f5f; margin-top: 3px;">
                    on this class's own logit, over all {num_tokens} tokens
                </div>
            </div>
            <span style="font-size: 20px; color: #666;">=</span>
            <div style="text-align: center;">
                <div style="font-size: 12px; color: #6d6d6d; margin-bottom: 2px;">Logit({
        _escape(class_name)
    })</div>
                <div style="font-size: 18px; color: {class_color}; font-weight: 600;">{
        class_logit:+.4f}</div>
            </div>
            <span style="font-size: 20px; color: #666; margin: 0 9px;">\u2192</span>
            <div style="text-align: center; padding: 8px 14px; background: {prediction_color}22;
                        border: 1px solid {prediction_color}; border-radius: 6px;">
                <div style="font-size: 12px; color: #999; margin-bottom: 2px;">Prediction</div>
                <div style="font-size: 16px; color: {prediction_color}; font-weight: 600;">{
        _escape(predicted_class)
    }</div>
            </div>
        </div>

        <div style="margin-top: 14px; padding-top: 12px; border-top: 1px solid #2a2a2a;">
            <div style="font-size: 11px; color: #5f5f5f; margin-bottom: 8px; text-align: center;">
                "Effect of all words" ({net:+.4f}) splits into:
            </div>
            {
        _effect_bar(
            f"Words raising {_escape(class_name)}'s logit",
            pos_sum,
            pos_w,
            f"linear-gradient(to right,{COLOR_TOWARD},#ee5253)",
        )
    }
            {
        _effect_bar(
            f"Words lowering {_escape(class_name)}'s logit",
            neg_sum,
            neg_w,
            f"linear-gradient(to right,{COLOR_AWAY},#00a8a8)",
        )
    }
        </div>
    </div>
    """

    header_html = f"""
    <div style="display:flex;align-items:center;gap:13px;flex-wrap:wrap;margin-bottom:11px;">
        <div style="padding:6px 14px;background:{prediction_color}22;border:1px solid {prediction_color};
                    border-radius:6px;">
            <span style="font-size:12px;color:#a5a5a5;">Prediction</span>
            <span style="font-size:16px;color:{prediction_color};font-weight:700;margin-left:9px;">
                {_escape(predicted_class)}
            </span>
        </div>
        <div style="font-size:13px;color:#c0c0c0;">
            {confidence * 100:.0f}% confident \u2014 highest logit among {len(names)}
            class{"es" if len(names) != 1 else ""}
            {"(matches the explained class)" if is_winner else f"(explained class here is {_escape(class_name)})"}.
        </div>
    </div>
    """

    return f"""
    <div style="background: rgba(255,255,255,0.03); border: 1px solid #333; border-radius: 8px;
                padding: 16px 18px; margin-bottom: 17px; overflow: visible;">

        <!-- Logits per class (incl. verdict) -->
        <div style="background:rgba(0,0,0,0.2);border-radius:6px;padding:12px 14px;
                    margin-bottom:11px;overflow:visible;">
            {header_html}
            <div style="font-size:12px;color:#6d6d6d;text-transform:uppercase;letter-spacing:0.5px;
                        margin-bottom:6px;padding-top:9px;border-top:1px solid #2a2a2a;overflow:visible;">
                Class breakdown{info_icon}
            </div>
            {class_table_html}
        </div>

        <!-- Decision ledger for the explained class -->
        {ledger_html}

        <div style="font-size: 12px; color: #6a6a6a; margin-top: 10px; line-height: 1.6;">
            Note: the word attributions below (and the bars above) are for
            <b>{_escape(class_name)}'s own logit only</b> \u2014 a word can move several
            classes' logits at once, by different amounts, so switching the explained
            class can change which words look important.<br>
            Sums cover all {num_tokens} tokens; the chart below lists only the strongest {top_k} per side.
        </div>
    </div>
    """


def _build_bar_row(
    neg_token: str,
    neg_sum_val: float,
    neg_count: int,
    neg_bundle_id: int,
    pos_token: str,
    pos_sum_val: float,
    pos_count: int,
    pos_bundle_id: int,
    max_val: float,
    unique_id: str,
) -> str:
    """Build one row of the diverging bar chart table.

    Left side (``neg_*``) lowers the explained class's logit (``COLOR_AWAY``);
    right side (``pos_*``) raises it (``COLOR_TOWARD``).
    """
    neg_width = (abs(neg_sum_val) / max_val * 100) if neg_sum_val else 0
    pos_width = (abs(pos_sum_val) / max_val * 100) if pos_sum_val else 0

    def _fmt_value(sum_val: float, count: int) -> str:
        if count > 1:
            return f"{sum_val:.4f} ({count})"
        return f"{sum_val:.4f}"

    # Negative cell (lowers the explained class's logit)
    if neg_token:
        display_token = neg_token.strip()
        neg_display = _fmt_value(neg_sum_val, neg_count)
        neg_cell = f"""
            <td style="text-align: right; padding-right: 10px; font-size: 13px; color: #999; white-space: nowrap;">
                {neg_display}
            </td>
            <td style="width: 30%; padding: 2px 8px 2px 0;">
                <div style="display: flex; justify-content: flex-end;">
                    <div style="width: {neg_width}%; height: 20px;
                                background: linear-gradient(to left, {COLOR_AWAY}, #00a8a8);
                                border-radius: 3px; min-width: 4px;"></div>
                </div>
            </td>
            <td class="bar-token-{unique_id}" data-bundle-id="{neg_bundle_id}"
                style="text-align: right; padding-right: 16px; padding-left: 12px; font-size: 14px;
                       color: #e6e6e6; max-width: 150px; overflow: hidden;
                       text-overflow: ellipsis; white-space: nowrap; cursor: pointer;">
                {_escape(display_token)}
            </td>
        """
    else:
        neg_cell = "<td></td><td style='width: 30%;'></td><td></td>"

    # Positive cell (raises the explained class's logit)
    if pos_token:
        display_token = pos_token.strip()
        pos_display = _fmt_value(pos_sum_val, pos_count)
        pos_cell = f"""
            <td class="bar-token-{unique_id}" data-bundle-id="{pos_bundle_id}"
                style="text-align: left; padding-left: 16px; padding-right: 12px; font-size: 14px;
                       color: #e6e6e6; max-width: 150px; overflow: hidden;
                       text-overflow: ellipsis; white-space: nowrap; cursor: pointer;">
                {_escape(display_token)}
            </td>
            <td style="width: 30%; padding: 2px 0 2px 8px;">
                <div style="display: flex; justify-content: flex-start;">
                    <div style="width: {pos_width}%; height: 20px;
                                background: linear-gradient(to right, {COLOR_TOWARD}, #ee5253);
                                border-radius: 3px; min-width: 4px;"></div>
                </div>
            </td>
            <td style="text-align: left; padding-left: 10px; font-size: 13px; color: #999; white-space: nowrap;">
                {pos_display}
            </td>
        """
    else:
        pos_cell = "<td></td><td style='width: 30%;'></td><td></td>"

    return f"<tr>{neg_cell}<td style='width: 2px; background: #555;'></td>{pos_cell}</tr>"


def _build_token_spans(bundles: list, max_abs: float, unique_id: str) -> str:
    """Build the inline highlighted-text spans from bundled tokens."""
    html_parts: list[str] = []

    for idx, (display_text, single_value, sum_value, token_count, bundle_id) in enumerate(bundles):
        if not display_text.strip():
            continue

        bg_color, text_color = _get_color_for_value(sum_value, max_abs)
        safe_text = _escape(display_text)

        if display_text.startswith(" "):
            space_html = "<span style='display: inline;'> </span>"
            safe_text = _escape(display_text.lstrip())
        else:
            space_html = ""

        if bg_color == "transparent":
            style = f"color: {text_color}; padding: 2px 3px; display: inline; line-height: 1.8;"
        else:
            style = (
                f"background-color: {bg_color}; color: {text_color}; "
                f"padding: 2px 4px; border-radius: 3px; cursor: pointer; "
                f"display: inline; line-height: 1.8; transition: all 0.15s ease;"
            )

        html_parts.append(
            f'{space_html}<span class="token-{unique_id}" '
            f'data-shap-sum="{sum_value:.4f}" data-shap-single="{single_value:.4f}" '
            f'data-count="{token_count}" data-bundle-id="{bundle_id}" '
            f'style="{style}">{safe_text}</span>'
        )

    return "".join(html_parts)


def _build_shap_page_shell(
    unique_id: str,
    class_name,
    summary_html: str,
    bars_html: str,
    tokens_html: str,
) -> str:
    """Assemble the full SHAP visualization page: styles, structure, and script."""
    tooltip_id = f"shap-tooltip-{unique_id}"
    container_id = f"shap-container-{unique_id}"
    text_container_id = f"shap-text-container-{unique_id}"
    class_label = _escape(class_name)
    class_name_js = json.dumps(str(class_name))

    return f"""
    <style>
        #{container_id} * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        #{container_id} {{
            font-family: {FONT_STACK};
            background-color: #0e1117;
            color: #c8c8c8;
            padding: 13px;
            font-size: 14px;
        }}
        #{container_id} .shap-tooltip {{
            position: fixed;
            background: #1e1e1e;
            border: 1px solid #444;
            border-radius: 4px;
            padding: 7px 11px;
            font-size: 13px;
            color: #fff;
            pointer-events: none;
            z-index: 10000;
            box-shadow: 0 2px 8px rgba(0,0,0,0.3);
            display: none;
            font-family: {FONT_STACK};
        }}
        #{container_id} .token-{unique_id}:hover {{
            outline: 2px solid #fff;
            outline-offset: 1px;
        }}
        #{container_id} .token-{unique_id}.highlighted {{
            outline: 3px solid #ffd700;
            outline-offset: 2px;
            box-shadow: 0 0 12px rgba(255, 215, 0, 0.6);
        }}
        #{container_id} .bar-token-{unique_id} {{
            transition: all 0.15s ease;
        }}
        #{container_id} .bar-token-{unique_id}:hover {{
            color: #ffd700 !important;
            text-shadow: 0 0 8px rgba(255, 215, 0, 0.5);
        }}
        #{container_id} .section-label {{
            margin-bottom: 7px;
            font-size: 13px;
            color: #888;
            font-weight: 600;
        }}
        #{container_id} .header-label {{
            font-weight: 600;
            font-size: 14px;
        }}
    </style>

    <div id="{container_id}">
        <div id="{tooltip_id}" class="shap-tooltip"></div>

        <!-- Contribution Summary -->
        {summary_html}

        <!-- Header -->
        <div style="display: flex; justify-content: center; margin-bottom: 11px; gap: 40px;">
            <span class="header-label" style="color: {COLOR_AWAY};">
                \u2190 Lowers {class_label}'s logit
            </span>
            <span class="header-label" style="color: {COLOR_TOWARD};">
                Raises {class_label}'s logit \u2192
            </span>
        </div>

        <!-- Diverging Bar Chart -->
        <div style="background: rgba(255,255,255,0.05); border-radius: 8px;
                    padding: 11px; margin-bottom: 17px;">
            <table style="width: 100%; border-collapse: collapse;">
                {bars_html}
            </table>
        </div>

        <!-- Highlighted Text Section -->
        <div class="section-label">
            Full Text with Token Contributions to {class_label}'s logit:
        </div>
        <div id="{text_container_id}" style="line-height: 2.2; font-size: 14px; padding: 13px;
                    background: rgba(255,255,255,0.05); border-radius: 8px;">
            {tokens_html}
        </div>

        <!-- Legend -->
        <div style="margin-top: 11px; font-size: 12px; color: #888;
                    display: flex; gap: 20px; justify-content: center; flex-wrap: wrap;">
            <span style="display: flex; align-items: center; gap: 5px;">
                <span style="display: inline-block; width: 13px; height: 13px;
                             background: {COLOR_TOWARD}; border-radius: 2px;"></span>
                Raises {class_label}'s logit
            </span>
            <span style="display: flex; align-items: center; gap: 5px;">
                <span style="display: inline-block; width: 13px; height: 13px;
                             background: {COLOR_AWAY}; border-radius: 2px;"></span>
                Lowers {class_label}'s logit
            </span>
            <span style="color: #666;">| Hover over tokens for SHAP values</span>
        </div>
    </div>

    <script>
        (function() {{
            var container = document.getElementById('{container_id}');
            if (!container) return;

            var tooltip = document.getElementById('{tooltip_id}');
            var textContainer = document.getElementById('{text_container_id}');
            var className = {class_name_js};

            if (!tooltip || !textContainer) return;

            var tokens = container.querySelectorAll('.token-{unique_id}');
            for (var i = 0; i < tokens.length; i++) {{
                (function(token) {{
                    token.addEventListener('mouseenter', function(e) {{
                        var shapSum = parseFloat(token.getAttribute('data-shap-sum'));
                        var shapSingle = parseFloat(token.getAttribute('data-shap-single'));
                        var count = parseInt(token.getAttribute('data-count'));
                        var dir = shapSum >= 0 ? '\u2191 raises' : '\u2193 lowers';

                        var text;
                        if (count > 1) {{
                            var dirSingle = shapSingle >= 0 ? '\u2191 raises' : '\u2193 lowers';
                            text = dir + ' ' + className + ' by ' + Math.abs(shapSum).toFixed(4) +
                                ' logits (' + count + ' tokens, ' + dirSingle + ' ' +
                                Math.abs(shapSingle).toFixed(4) + ' each)';
                        }} else {{
                            text = dir + ' ' + className + ' by ' + Math.abs(shapSum).toFixed(4) + ' logits';
                        }}
                        tooltip.textContent = text;
                        tooltip.style.display = 'block';
                    }});

                    token.addEventListener('mousemove', function(e) {{
                        tooltip.style.left = (e.clientX + 12) + 'px';
                        tooltip.style.top = (e.clientY - 28) + 'px';
                    }});

                    token.addEventListener('mouseleave', function() {{
                        tooltip.style.display = 'none';
                    }});
                }})(tokens[i]);
            }}

            // Bar chart hover -> highlight corresponding text token
            var barTokens = container.querySelectorAll('.bar-token-{unique_id}');
            for (var j = 0; j < barTokens.length; j++) {{
                (function(barToken) {{
                    barToken.addEventListener('mouseenter', function(e) {{
                        var bundleId = barToken.getAttribute('data-bundle-id');
                        if (bundleId && bundleId !== '-1') {{
                            var textToken = textContainer.querySelector('.token-{unique_id}[data-bundle-id="' + bundleId + '"]');
                            if (textToken) {{
                                textToken.classList.add('highlighted');
                                textToken.scrollIntoView({{ behavior: 'smooth', block: 'nearest' }});
                            }}
                        }}
                    }});

                    barToken.addEventListener('mouseleave', function(e) {{
                        var bundleId = barToken.getAttribute('data-bundle-id');
                        if (bundleId && bundleId !== '-1') {{
                            var textToken = textContainer.querySelector('.token-{unique_id}[data-bundle-id="' + bundleId + '"]');
                            if (textToken) {{
                                textToken.classList.remove('highlighted');
                            }}
                        }}
                    }});
                }})(barTokens[j]);
            }}
        }})();
    </script>
    """


# ─────────────────────────────────────────────────────────────────────────────
# Public: SHAP full visualization
# ─────────────────────────────────────────────────────────────────────────────


def build_shap_html(
    shap_values,
    class_name: str = "POSITIVE",
    top_k: int = 10,
    unique_id: str | None = None,
) -> str:
    """
    Create a full HTML visualization for SHAP token-level explanations.

    Uses **per-class attribution**: token values are ``class_name``'s own SHAP
    values, i.e. how much each token raises (positive) or lowers (negative)
    ``class_name``'s logit. This is well-defined for any number of output
    classes K (binary or multiclass) — there is no arbitrarily chosen rival
    class and no ~2x inflation from subtracting two classes' SHAP values.

    The prediction shown is ``argmax_k logit_k`` over *all* available output
    classes, and confidence is the softmax probability of the winning class
    — both computed once, independently of which class is being explained.

    Args:
        shap_values: SHAP Explanation object (e.g., from explainer([text])).
        class_name: The class whose logit is explained by the token colours
            and bar chart below (default "POSITIVE"). Must be one of
            ``shap_values.output_names``; falls back to the first output
            name otherwise.
        top_k: Number of strongest token bundles per side in the bar chart.
        unique_id: Optional DOM namespace identifier. Auto-generated if None.

    Returns:
        str: Self-contained HTML string for rendering with st.html.
    """
    if unique_id is None:
        unique_id = uuid.uuid4().hex[:8]

    names = _output_names(shap_values)
    if class_name not in names:
        class_name = names[0]

    parts = _all_class_parts(shap_values, names)
    logits = np.array([parts[n][3] for n in names], dtype=float)
    probs = _softmax(logits)
    pred_i = int(np.argmax(logits))
    predicted_class = names[pred_i]
    confidence = float(probs[pred_i])

    # Per-class attribution: explain `class_name`'s own logit directly, no
    # arbitrary rival class required — valid for any number of classes.
    class_base, values_arr, class_net, class_logit = parts[class_name]
    tokens = list(shap_values[0, :, class_name].data)

    pos_sum = float(values_arr[values_arr > 0].sum())  # raises class_name's logit
    neg_sum = float(values_arr[values_arr < 0].sum())  # lowers class_name's logit
    net = pos_sum + neg_sum  # == class_net

    is_winner = str(predicted_class) == str(class_name)
    prediction_color = COLOR_TOWARD if is_winner else COLOR_AWAY

    values = list(values_arr)
    bundles = bundle_consecutive_tokens(tokens, values)

    df = pd.DataFrame(
        [
            {"token": text, "value": val, "sum_value": sum_val, "count": cnt, "bundle_id": bid}
            for text, val, sum_val, cnt, bid in bundles
            if text.strip()
        ]
    )

    if df.empty:
        return "<div style='color: #888; font-size: 14px;'>No tokens to display</div>"

    summary_html = _build_summary_html(
        num_tokens=len(values),
        class_name=class_name,
        names=names,
        logits=logits,
        probs=probs,
        pred_i=pred_i,
        class_base=class_base,
        class_net=class_net,
        class_logit=class_logit,
        pos_sum=pos_sum,
        neg_sum=neg_sum,
        net=net,
        predicted_class=predicted_class,
        prediction_color=prediction_color,
        confidence=confidence,
        top_k=top_k,
        unique_id=unique_id,
    )

    # ── Bar chart rows ────────────────────────────────────────────────── #
    top_positive = df[df["sum_value"] > 0].nlargest(top_k, "sum_value")
    top_negative = df[df["sum_value"] < 0].nsmallest(top_k, "sum_value")
    max_val = max(df["sum_value"].abs().max(), 1e-10)

    neg_list = list(top_negative.itertuples())
    pos_list = list(top_positive.itertuples())

    bars_html = ""
    for i in range(max(len(neg_list), len(pos_list))):
        neg_t = neg_list[i].token if i < len(neg_list) else ""
        neg_sv = neg_list[i].sum_value if i < len(neg_list) else 0
        neg_cnt = neg_list[i].count if i < len(neg_list) else 0
        neg_bid = neg_list[i].bundle_id if i < len(neg_list) else -1
        pos_t = pos_list[i].token if i < len(pos_list) else ""
        pos_sv = pos_list[i].sum_value if i < len(pos_list) else 0
        pos_cnt = pos_list[i].count if i < len(pos_list) else 0
        pos_bid = pos_list[i].bundle_id if i < len(pos_list) else -1
        bars_html += _build_bar_row(
            neg_t,
            neg_sv,
            neg_cnt,
            neg_bid,
            pos_t,
            pos_sv,
            pos_cnt,
            pos_bid,
            max_val,
            unique_id,
        )

    tokens_html = _build_token_spans(bundles, max_val, unique_id)
    return _build_shap_page_shell(unique_id, class_name, summary_html, bars_html, tokens_html)


# ─────────────────────────────────────────────────────────────────────────────
# Mutation History Cards
# ─────────────────────────────────────────────────────────────────────────────


def build_arrow_connector_html(arrow_mut_html: str, badge: str, bg_col: str, txt_col: str) -> str:
    """
    Build the arrow connector row between two step cards.

    Args:
        arrow_mut_html: Pre-formatted HTML for the mutation operator name.
        badge: Badge label text (e.g. "Label Flip 🔴").
        bg_col: Badge background colour.
        txt_col: Badge text colour.

    Returns:
        HTML string for the connector.
    """
    return f"""<div style='text-align:center;padding:6px 8px;
                overflow-wrap:break-word;word-break:break-word;'>
        <div style='color:#aaa;font-size:13px;margin-bottom:5px;'>
            \u2193&nbsp;{arrow_mut_html}
        </div>
        <div>
            <span style='background:{bg_col};color:{txt_col};
                        padding:2px 10px;border-radius:10px;
                        font-size:11px;font-weight:700;'>
                {badge}
            </span>
        </div>
    </div>"""


def build_mutation_operator_html(operator_name: str | None) -> str:
    """
    Format the mutation operator name shown in the arrow connector.

    Args:
        operator_name: Raw operator string or None/empty.

    Returns:
        HTML fragment.
    """
    if not operator_name:
        return "<em style='color:#666;'>intermediate mutations — not stored</em>"

    escaped = _html.escape(operator_name)
    return (
        f"<code style='"
        f"color:#ccc;"
        f"background:rgba(255,255,255,0.08);"
        f"padding:1px 6px;"
        f"border-radius:3px;"
        f"font-size:12px;"
        f"overflow-wrap:break-word;"
        f"word-break:break-all;"
        f"white-space:normal;"
        f"'>{escaped}</code>"
    )


def build_static_card_html(
    css_id: str,
    hdr: str,
    content_html: str,
    ftr: str,
    card_style: str,
    max_height: str,
    hover_border: str,
    hover_glow: str,
) -> str:
    """Build a non-expandable (static) step card with hover effect."""
    c = css_id
    css = (
        f"<style>"
        f"#{c}sc{{transition:border-color .2s,box-shadow .2s}}"
        f"#{c}sc:hover{{"
        f"border-color:{hover_border};"
        f"box-shadow:{hover_glow}}}"
        f"</style>"
    )
    return (
        f"{css}"
        f'<div id="{c}sc" style="{card_style}">{hdr}'
        f'<div style="font-size:14px;color:#ddd;line-height:1.65;'
        f'max-height:{max_height};overflow-y:auto;margin-bottom:8px;">'
        f"{content_html}</div>{ftr}</div>"
    )


def build_content_swap_card_html(
    css_id: str,
    card_style: str,
    hdr: str,
    collapsed_html: str,
    expanded_html: str,
    ftr: str,
    default_max_h: str,
    hover_border: str,
    hover_glow: str,
) -> str:
    """
    Build a content-swap step card.

    Click toggles between the context-collapsed diff and the full diff
    via CSS grid-template-rows transitions.
    """
    c = css_id
    txt_s = "font-size:14px;color:#ddd;line-height:1.65;"

    css = (
        f"<style>"
        f"#{c}cb{{display:none}}"
        f"#{c}lb{{display:block;cursor:pointer}}"
        f"#{c}lb .{c}cd{{transition:border-color .2s,box-shadow .2s}}"
        f"#{c}lb:hover .{c}cd{{"
        f"border-color:{hover_border};"
        f"box-shadow:{hover_glow}}}"
        f"#{c}cb:checked+#{c}lb .{c}ch{{transform:rotate(90deg)}}"
        # collapsed grid
        f".{c}cg{{display:grid;grid-template-rows:1fr;"
        f"transition:grid-template-rows .4s ease}}"
        f".{c}cg>div{{overflow:hidden;opacity:1;"
        f"transition:opacity .2s ease}}"
        f"#{c}cb:checked+#{c}lb .{c}cg{{grid-template-rows:0fr}}"
        f"#{c}cb:checked+#{c}lb .{c}cg>div{{opacity:0}}"
        # expanded grid
        f".{c}eg{{display:grid;grid-template-rows:0fr;"
        f"transition:grid-template-rows .4s ease}}"
        f".{c}eg>div{{overflow:hidden;opacity:0;"
        f"transition:opacity .2s ease .15s}}"
        f"#{c}cb:checked+#{c}lb .{c}eg{{grid-template-rows:1fr}}"
        f"#{c}cb:checked+#{c}lb .{c}eg>div{{opacity:1}}"
        f"</style>"
    )

    return (
        f"{css}"
        f'<input type="checkbox" id="{c}cb">'
        f'<label id="{c}lb" for="{c}cb">'
        f'<div class="{c}cd" style="{card_style}">{hdr}'
        f'<div class="{c}cg"><div>'
        f'<div style="{txt_s}max-height:{default_max_h};'
        f'overflow-y:auto;margin-bottom:8px;">'
        f"{collapsed_html}</div></div></div>"
        f'<div class="{c}eg"><div>'
        f'<div style="{txt_s}max-height:2000px;'
        f'overflow-y:auto;margin-bottom:8px;">'
        f"{expanded_html}</div></div></div>"
        f"{ftr}</div></label>"
    )


def build_height_toggle_card_html(
    css_id: str,
    card_style: str,
    hdr: str,
    content_html: str,
    ftr: str,
    default_max_h: str,
    hover_border: str,
    hover_glow: str,
) -> str:
    """
    Build a height-toggle step card.

    Click extends max-height when collapsed and expanded HTML are identical.
    """
    c = css_id
    txt_s = "font-size:14px;color:#ddd;line-height:1.65;"

    css = (
        f"<style>"
        f"#{c}cb{{display:none}}"
        f"#{c}lb{{display:block;cursor:pointer}}"
        f"#{c}lb .{c}cd{{transition:border-color .2s,box-shadow .2s}}"
        f"#{c}lb:hover .{c}cd{{"
        f"border-color:{hover_border};"
        f"box-shadow:{hover_glow}}}"
        f"#{c}cb:checked+#{c}lb .{c}ch{{transform:rotate(90deg)}}"
        f".{c}tx{{max-height:{default_max_h};overflow:hidden;"
        f"transition:max-height .5s ease;margin-bottom:8px}}"
        f"#{c}cb:checked+#{c}lb .{c}tx{{"
        f"max-height:2000px;overflow-y:auto}}"
        f"</style>"
    )

    return (
        f"{css}"
        f'<input type="checkbox" id="{c}cb">'
        f'<label id="{c}lb" for="{c}cb">'
        f'<div class="{c}cd" style="{card_style}">{hdr}'
        f'<div class="{c}tx" style="{txt_s}">'
        f"{content_html}</div>"
        f"{ftr}</div></label>"
    )


def build_card_header(step_index: int, label: str, css_id: str, is_expandable: bool) -> str:
    """Build the header line for a step card."""
    chevron = (
        f'<span class="{css_id}ch" style="display:inline-block;font-size:9px;'
        f"color:#666;margin-left:6px;"
        f'transition:transform .35s ease;">\u25b6</span>'
        if is_expandable
        else ""
    )
    return (
        f'<div style="font-size:11px;color:#888;font-weight:700;'
        f"text-transform:uppercase;letter-spacing:.6px;"
        f'margin-bottom:6px;">'
        f"Step {step_index} \u00b7 {label}{chevron}</div>"
    )


def build_card_footer(pred: str, pred_color: str, conf_str: str) -> str:
    """Build the footer line (prediction + confidence) for a step card."""
    return (
        f'<div style="display:flex;gap:24px;font-size:13px;">'
        f'<span><span style="color:#888;">Prediction:&nbsp;</span>'
        f'<b style="color:{pred_color};">{_html.escape(pred)}</b></span>'
        f'<span><span style="color:#888;">Confidence:&nbsp;</span>'
        f'<b style="color:#ccc;">{conf_str}</b></span></div>'
    )


def build_card_style(is_defect: bool) -> str:
    """Return the inline style string for a step card container."""
    border = "#ff4444" if is_defect else "#555555"
    bg = "rgba(255,68,68,0.07)" if is_defect else "rgba(255,255,255,0.03)"
    return (
        f"border:1px solid {border};border-radius:8px;"
        f"padding:12px 16px;margin:2px 0 4px 0;background:{bg};"
    )


def get_card_hover_styles(is_defect: bool) -> tuple[str, str]:
    """Return (hover_border, hover_glow) for card hover effect."""
    if is_defect:
        return "#ff4444", "0 0 18px rgba(255,68,68,.35), 0 0 6px rgba(255,68,68,.2)"
    return "#999", "0 0 18px rgba(255,255,255,.15), 0 0 6px rgba(255,255,255,.08)"
