"""Model Coverages page: plots the coverage metrics of the selected run."""

from __future__ import annotations

import streamlit as st

from streamlit_visualization import model_coverages_utils
from streamlit_visualization.shared_state import get_global_store, get_run_data_cached

st.set_page_config(layout="wide")

st.title("Model Coverages")
st.divider()


def _resolve_run_id() -> str | None:
    """Return the run ID selected on the Overview page, if any."""
    g = get_global_store()
    return g.get("current_run_id") or st.session_state.get("loaded_run_id")


run_id = _resolve_run_id()
if not run_id:
    st.error("Please select a run in the Overview page.")
    st.stop()

# Pull shared cached data (cross-tab) and mirror it to this session
shared = get_run_data_cached(run_id)

model_cov = st.session_state.get("model_coverage_df")
if model_cov is None or getattr(model_cov, "empty", True):
    model_cov = shared.get("model_coverage_df")
    st.session_state["model_coverage_df"] = model_cov

if model_cov is None or model_cov.empty:
    st.info("Model coverage data not available.")
    st.stop()

# coverages
coverages = model_cov["CoverageName"].unique()
for coverage_name in coverages:
    if "total" in coverage_name:
        st.subheader(coverage_name)
        st.write("The development of the total coverage over the iterations")
        fig = model_coverages_utils.create_total_coverage_fig(
            model_cov, coverage_name, show_title=False
        )
        st.plotly_chart(fig, key=f"fig_{coverage_name}_total")
    if "new" in coverage_name:
        st.subheader(coverage_name)
        st.write(
            "The development of the new coverage over the iterations. "
            "Each bar is colored by the batch that were sent to the model in that iteration."
        )
        fig = model_coverages_utils.create_new_coverage_fig(
            model_cov, coverage_name, show_title=False
        )
        st.plotly_chart(fig)
    if "batch" in coverage_name:
        st.subheader(coverage_name)
        st.write(
            "The development of the batch coverage over the iterations."
            "Each bar corresponds to the total coverage achieved in this iteration and each bar "
            "is colored by the batch that were sent to the model in that iteration."
        )
        fig = model_coverages_utils.create_batch_coverage_fig(
            model_cov, coverage_name, show_title=False
        )
        st.plotly_chart(fig)
