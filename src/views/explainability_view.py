"""Dedicated Explainable AI (XAI) workspace for CredSight AI.

Provides:
1. Global Feature Importance (saved permutation importance + live SHAP / standardized coef magnitude)
2. Individual Prediction Breakdown (exact additive waterfall, positive vs. negative contributing factors,
   and verified mathematical reconciliation against model output).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import build_feature_importance_chart, build_global_shap_bar_chart
from src.data_loader import FEATURE_COLUMNS
from src.explainability import (
    build_contribution_waterfall_chart,
    compute_global_importance,
    explain_applicant,
)
from src.predict import is_model_trained, probability_to_credit_score, probability_to_risk_tier
from src.services import (
    get_available_model_names,
    get_cached_metrics,
    get_cached_model,
    get_held_out_test_split,
)
from src.styles import render_info_banner, render_kpi_card, render_mock_banner, render_stat_rows


@st.cache_data(show_spinner=False)
def _cached_global_shap(model_name: str, sample_size: int = 250) -> tuple[pd.DataFrame, str]:
    X_test, _ = get_held_out_test_split()
    sample = X_test.sample(n=min(sample_size, len(X_test)), random_state=42)
    pipe = get_cached_model(model_name)
    if pipe is None:
        return pd.DataFrame(), "Unavailable"
    return compute_global_importance(pipe, sample)


def render_explainability_page() -> None:
    """Render the dedicated Explainable AI view."""
    if not is_model_trained():
        render_mock_banner("Models Not Trained", "Train models in ML Intelligence to enable Explainable AI.")
        return

    artifacts = get_cached_metrics() or {}
    champ_model = artifacts.get("champion_model", "Gradient Boosting")
    model_names = get_available_model_names(artifacts) or [champ_model]
    default_idx = model_names.index(champ_model) if champ_model in model_names else 0

    render_info_banner(
        "Transparent Model Explainability (XAI)",
        "Uses exact SHAP TreeExplainer for tree ensembles and exact additive linear attribution for Logistic Regression. "
        "Gradient Boosting & Logistic Regression attributions are reported honestly in log-odds; Random Forest & Decision Tree in probability space.",
        icon_name="Eye",
    )

    selected_model = st.selectbox(
        "Select Trained Model to Explain",
        options=model_names,
        index=default_idx,
        key="xai_model_select",
    )

    tab_global, tab_local = st.tabs(["Global Feature Importance", "Individual Prediction Breakdown"])

    # =====================================================
    # TAB 1: GLOBAL FEATURE IMPORTANCE
    # =====================================================
    with tab_global:
        g_left, g_right = st.columns(2)
        with g_left:
            with st.container(border=True):
                perm_rows = artifacts.get("feature_importances", {}).get(selected_model, [])
                st.plotly_chart(
                    build_feature_importance_chart(perm_rows, selected_model, height=430),
                    width="stretch",
                )
                st.caption("Saved permutation importance (ROC-AUC decrease on held-out test sample, 3 repeats).")

        with g_right:
            with st.container(border=True):
                with st.spinner(f"Computing global attribution for {selected_model} on held-out test sample..."):
                    imp_df, unit_label = _cached_global_shap(selected_model, sample_size=250)
                if not imp_df.empty:
                    st.plotly_chart(
                        build_global_shap_bar_chart(imp_df, unit_label, selected_model, top_n=12, height=430),
                        width="stretch",
                    )
                    st.caption(f"Live computation on 250 stratified held-out test accounts · Metric: {unit_label}.")
                else:
                    st.info("Global attribution unavailable for this model artifact.")

        if not imp_df.empty:
            with st.container(border=True):
                st.markdown(
                    "<div style='font-size: 0.92rem; font-weight: 700; color: #E5E9F0; margin-bottom: 0.4rem;'>Ranked Feature Importance Table (Transformed Features)</div>",
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    imp_df.head(20).rename(
                        columns={"feature": "Transformed Feature", "label": "Display Label", "importance": unit_label}
                    ),
                    width="stretch",
                    hide_index=True,
                )

    # =====================================================
    # TAB 2: INDIVIDUAL PREDICTION BREAKDOWN
    # =====================================================
    with tab_local:
        X_test, y_test = get_held_out_test_split()
        has_last = "uci_last_applicant" in st.session_state

        source_opts = ["Held-Out Test Account"]
        if has_last:
            source_opts.insert(0, "Last Assessed Applicant (Credit Assessment)")

        s1, s2 = st.columns([1.3, 1.7])
        with s1:
            source = st.radio("Account Source", options=source_opts, horizontal=False, key="xai_src_radio")

        if source.startswith("Last Assessed") and has_last:
            app_dict = st.session_state["uci_last_applicant"]
            applicant_df = pd.DataFrame([{c: float(app_dict.get(c, 0.0)) for c in FEATURE_COLUMNS}])
            actual_label_text = "Unobserved (New Applicant)"
        else:
            with s2:
                pos = st.slider(
                    "Held-Out Test Row Position",
                    min_value=0,
                    max_value=len(X_test) - 1,
                    value=0,
                    step=1,
                    key="xai_test_idx",
                )
            applicant_df = X_test.iloc[[pos]][FEATURE_COLUMNS].reset_index(drop=True)
            actual_val = int(y_test.iloc[pos])
            actual_label_text = "Default (1)" if actual_val == 1 else "Non-Default (0)"

        pipe = get_cached_model(selected_model)
        with st.spinner(f"Explaining prediction with {selected_model}..."):
            exp = explain_applicant(applicant_df, pipeline=pipe, max_features=12)

        pred_prob_pct = exp["predicted_prob"] * 100.0
        credit_score = probability_to_credit_score(exp["predicted_prob"])
        risk_tier, _ = probability_to_risk_tier(exp["predicted_prob"], threshold=0.50)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Predicted P(Default)", f"{pred_prob_pct:.2f}%", f"Risk Tier: {risk_tier}", "Gauge", "crimson" if pred_prob_pct >= 50 else "emerald")
        with k2:
            render_kpi_card("Credit Score Proxy", str(credit_score), "Linear map (300–850)", "ShieldCheck", "silver")
        with k3:
            render_kpi_card("Actual Outcome", actual_label_text, "Ground-truth label", "CheckCircle", "silver")
        with k4:
            unit_lbl = "pp" if exp["space"] == "probability" else "log-odds"
            render_kpi_card(
                "Base → Output",
                f"{exp['base_value']*100:.1f}% → {exp['output_value']*100:.1f}%"
                if exp["space"] == "probability"
                else f"{exp['base_value']:.2f} → {exp['output_value']:.2f}",
                f"Space: {unit_lbl}",
                "Eye",
                "emerald",
            )

        st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.plotly_chart(build_contribution_waterfall_chart(exp, height=400), width="stretch")

        # Positive vs Negative Contributing Factors
        pf_col, nf_col = st.columns(2)
        unit_fmt = (lambda x: f"{x*100:+.2f} pp") if exp["space"] == "probability" else (lambda x: f"{x:+.4f} log-odds")

        with pf_col:
            with st.container(border=True):
                st.markdown(
                    "<div style='font-size: 0.9rem; font-weight: 700; color: #FB7185; margin-bottom: 0.45rem;'>Risk-Increasing Factors (Positive Contribution)</div>",
                    unsafe_allow_html=True,
                )
                pos_items = exp.get("positive_factors", [])
                if pos_items:
                    rows = [(f"{c['display_name']}  ({c['value']})", unit_fmt(c["impact"])) for c in pos_items]
                    st.markdown(render_stat_rows(rows), unsafe_allow_html=True)
                else:
                    st.caption("No substantial risk-increasing drivers for this profile.")

        with nf_col:
            with st.container(border=True):
                st.markdown(
                    "<div style='font-size: 0.9rem; font-weight: 700; color: #34D399; margin-bottom: 0.45rem;'>Risk-Reducing Factors (Negative Contribution)</div>",
                    unsafe_allow_html=True,
                )
                neg_items = exp.get("negative_factors", [])
                if neg_items:
                    rows = [(f"{c['display_name']}  ({c['value']})", unit_fmt(c["impact"])) for c in neg_items]
                    st.markdown(render_stat_rows(rows), unsafe_allow_html=True)
                else:
                    st.caption("No substantial risk-reducing drivers for this profile.")
