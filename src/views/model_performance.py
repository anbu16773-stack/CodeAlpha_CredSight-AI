"""ML Intelligence Lab displaying real held-out evaluation benchmarks, curves, calibration, and training controls."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import (
    build_calibration_chart,
    build_confusion_matrix_chart,
    build_feature_importance_chart,
    build_model_comparison_chart,
    build_pr_curve_chart,
    build_roc_curve_chart,
)
from src.services import (
    get_available_model_names,
    get_cached_metrics,
    get_calibration_curves_data,
    get_champion_row,
)
from src.styles import render_info_banner, render_kpi_card, render_mock_banner, render_stat_rows
from src.views.model_management import render_model_management_page


def render_model_analytics_page() -> None:
    """Render the ML Intelligence workspace."""
    artifacts = get_cached_metrics()
    if not artifacts:
        render_mock_banner(
            "Models Not Trained Yet",
            "Switch to the Training & Registry tab below to train all four classifiers on the UCI dataset.",
        )
        render_model_management_page()
        return

    champ = artifacts["champion_model"]
    champ_row = get_champion_row(artifacts)

    render_info_banner(
        f"ML Intelligence Lab · Champion: {champ}",
        f"Benchmarked on {artifacts.get('test_records', 6000):,} stratified held-out test accounts "
        f"(trained on {artifacts.get('train_records', 24000):,} accounts with 3-fold Stratified CV).",
        icon_name="Cpu",
    )

    tab_board, tab_curves, tab_train = st.tabs(
        ["Model Leaderboard & Metrics", "Curves, Matrices & Calibration", "Training & Artifact Registry"]
    )

    metrics_df = pd.DataFrame(artifacts["comparison_table"])
    model_names = metrics_df["Model"].tolist()
    default_idx = model_names.index(champ) if champ in model_names else 0

    # =====================================================
    # TAB 1: LEADERBOARD & METRICS
    # =====================================================
    with tab_board:
        if champ_row:
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                render_kpi_card("Champion Model", champ_row["Model"], "Selected by ROC-AUC", "ShieldCheck", "emerald")
            with k2:
                render_kpi_card("ROC-AUC", f"{champ_row['ROC-AUC']:.4f}", f"CV: {champ_row['CV ROC-AUC Mean']:.3f} ± {champ_row['CV ROC-AUC Std']:.3f}", "ChartNoAxesCombined", "emerald")
            with k3:
                render_kpi_card("PR-AUC", f"{champ_row['PR-AUC']:.4f}", "Imbalance-aware metric", "Activity", "silver")
            with k4:
                render_kpi_card("Accuracy", f"{champ_row['Accuracy']:.2%}", f"τ = {artifacts.get('default_threshold', 0.50)}", "CheckCircle", "silver")
            with k5:
                render_kpi_card("F1-Score", f"{champ_row['F1-Score']:.4f}", f"P: {champ_row['Precision']:.3f} / R: {champ_row['Recall']:.3f}", "Gauge", "amber")

        st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.plotly_chart(build_model_comparison_chart(metrics_df, is_live=True, height=390), width="stretch")

        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.96rem; font-weight: 700; color: #E5E9F0; margin-bottom: 0.15rem;">
                    Full Evaluation Table (Actual Saved Metrics)
                </div>
                <div style="font-size: 0.78rem; color: #94A0B2; margin-bottom: 0.7rem;">
                    Evaluated at default threshold τ = 0.50 on identical held-out test records. Source: <code>models/model_metrics.json</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(
                metrics_df.style.format(
                    {
                        "Accuracy": "{:.4f}",
                        "Precision": "{:.4f}",
                        "Recall": "{:.4f}",
                        "F1-Score": "{:.4f}",
                        "ROC-AUC": "{:.4f}",
                        "PR-AUC": "{:.4f}",
                        "CV ROC-AUC Mean": "{:.4f}",
                        "CV ROC-AUC Std": "{:.4f}",
                        "Train Time (ms)": "{:,.1f}",
                        "Inference (ms/row)": "{:.3f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

        # Side-by-side trade-off summary cards
        st.caption(
            "Note on imbalance trade-offs: Logistic Regression, Decision Tree, and Random Forest use balanced class weights "
            "(higher recall, lower precision at τ = 0.50), whereas Gradient Boosting uses unadjusted priors "
            "(highest accuracy, precision, ROC-AUC, and PR-AUC at τ = 0.50). Adjust τ in Tools & Governance → Policy Simulator."
        )

    # =====================================================
    # TAB 2: CURVES, MATRICES & CALIBRATION
    # =====================================================
    with tab_curves:
        selected_model = st.selectbox(
            "Inspect Individual Classifier",
            options=model_names,
            index=default_idx,
            key="ml_lab_model_sel",
        )
        sel_row = metrics_df[metrics_df["Model"] == selected_model].iloc[0]

        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        with sc1:
            render_kpi_card("Accuracy", f"{sel_row['Accuracy']:.2%}", "Overall correct", "CheckCircle", "silver")
        with sc2:
            render_kpi_card("Precision", f"{sel_row['Precision']:.4f}", "Default class (1)", "Activity", "silver")
        with sc3:
            render_kpi_card("Recall", f"{sel_row['Recall']:.4f}", "Default capture", "ShieldAlert", "amber")
        with sc4:
            render_kpi_card("F1-Score", f"{sel_row['F1-Score']:.4f}", "Harmonic mean", "Gauge", "silver")
        with sc5:
            render_kpi_card("ROC-AUC", f"{sel_row['ROC-AUC']:.4f}", f"CV: {sel_row['CV ROC-AUC Mean']:.3f}", "ShieldCheck", "emerald")

        st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

        cl, cr = st.columns([1, 1.3])
        with cl:
            with st.container(border=True):
                cm = artifacts["confusion_matrices"][selected_model]
                st.plotly_chart(build_confusion_matrix_chart(cm, selected_model, is_live=True), width="stretch")
        with cr:
            with st.container(border=True):
                roc_data = {
                    name: (vals["fpr"], vals["tpr"], vals["auc"])
                    for name, vals in artifacts["roc_curves"].items()
                }
                st.plotly_chart(build_roc_curve_chart(roc_data, is_live=True, height=345), width="stretch")

        c_pr, c_imp = st.columns(2)
        with c_pr:
            with st.container(border=True):
                st.plotly_chart(build_pr_curve_chart(artifacts["pr_curves"], height=350), width="stretch")
        with c_imp:
            with st.container(border=True):
                imp_list = artifacts["feature_importances"].get(selected_model, [])
                st.plotly_chart(build_feature_importance_chart(imp_list, selected_model, height=350), width="stretch")

        # Live probability calibration curve computed strictly on held-out test split
        with st.container(border=True):
            avail_names = tuple(get_available_model_names(artifacts))
            if avail_names:
                with st.spinner("Computing held-out probability calibration curves..."):
                    cal_data = get_calibration_curves_data(avail_names)
                if cal_data:
                    st.plotly_chart(build_calibration_chart(cal_data, height=340), width="stretch")
                    st.caption(
                        "Computed directly on the exact 20% stratified held-out test set (quantile binning, 10 bins). "
                        "Balanced-weight models intentionally shift predicted probabilities upward toward 0.50."
                    )

    # =====================================================
    # TAB 3: TRAINING & REGISTRY
    # =====================================================
    with tab_train:
        render_model_management_page()
