"""CredSight AI — Institutional Credit Scoring & Risk Intelligence Platform.

Redesigned v3 architecture featuring a clean, grouped sidebar navigating to 7 cohesive modules:
1. Home (Executive SaaS Landing Page backed by live dataset & model telemetry)
2. Credit Assessment (Single Applicant Underwriting, Embedded XAI & Batch Portfolio Scoring)
3. Analytics Dashboard (Portfolio Risk Distributions, Limit/Debt Profiles & Segment Comparisons)
4. ML Intelligence (4-Classifier Leaderboard, Curves, Calibration & Training Registry)
5. Data Explorer (Schema & Missingness Audit, Correlations, Interactive Distributions & Data Grid)
6. Explainable AI (Global SHAP/Permutation Importance & Individual Additive Breakdown)
7. Tools & Governance (What-If, Policy Simulator, Fairness Audit, Data Quality, Drift, History, AI Analyst, Reports & Settings)
"""

from __future__ import annotations

import streamlit as st

from src.icons import get_icon_svg
from src.predict import is_model_trained
from src.services import get_cached_metadata, get_cached_metrics, get_champion_row
from src.styles import inject_custom_css, render_page_header
from src.views.ai_analyst import render_ai_analyst_page
from src.views.data_quality import render_data_quality_page
from src.views.dataset_explorer import render_dataset_explorer_page
from src.views.explainability_view import render_explainability_page
from src.views.fairness_analysis import render_fairness_analysis_page
from src.views.landing_page import render_landing_page
from src.views.model_monitoring import render_model_monitoring_page
from src.views.model_performance import render_model_analytics_page
from src.views.overview import render_overview_page
from src.views.policy_simulator import render_policy_simulator_page
from src.views.prediction import render_prediction_page
from src.views.prediction_history_view import render_prediction_history_page
from src.views.reports import render_reports_page
from src.views.settings import render_settings_page
from src.views.what_if_simulator import render_what_if_simulator_page

# Grouped sidebar navigation definition
NAV_GROUPS: list[tuple[str, list[dict[str, str]]]] = [
    (
        "Platform",
        [
            {"name": "Home", "icon": "Compass", "subtitle": "Executive Overview & Live Model Telemetry"},
            {"name": "Credit Assessment", "icon": "ShieldCheck", "subtitle": "Individual Risk Scoring, Batch CSV Underwriting & Local Explanation"},
            {"name": "Analytics Dashboard", "icon": "BarChart3", "subtitle": "Portfolio Risk Signals, Financial Profiles & Outcome Trends"},
        ],
    ),
    (
        "Intelligence",
        [
            {"name": "ML Intelligence", "icon": "Cpu", "subtitle": "Model Benchmarks, ROC/PR Curves, Calibration & Training Registry"},
            {"name": "Data Explorer", "icon": "Database", "subtitle": "Dataset Overview, Missingness, Correlations, Distributions & Dictionary"},
            {"name": "Explainable AI", "icon": "Eye", "subtitle": "Global Feature Importance, SHAP Attribution & Individual Factor Breakdown"},
        ],
    ),
    (
        "Governance",
        [
            {"name": "Tools & Governance", "icon": "Sliders", "subtitle": "Simulators, Fairness Audit, Drift Monitoring, History, Reports & Disclosures"},
        ],
    ),
]

PAGE_META: dict[str, dict[str, str]] = {
    item["name"]: item for _, items in NAV_GROUPS for item in items
}


def _set_nav(page_name: str) -> None:
    st.session_state["credsight_nav"] = page_name


def _render_tools_governance_hub() -> None:
    """Consolidated tabbed hub preserving every advanced CredSight AI capability."""
    tab_names = [
        "What-If Simulator",
        "Policy Simulator",
        "Fairness Audit",
        "Data Quality",
        "Drift Monitoring",
        "Prediction History",
        "AI Data Analyst",
        "Reports & Exports",
        "About & Governance",
    ]
    tabs = st.tabs(tab_names)
    with tabs[0]:
        render_what_if_simulator_page()
    with tabs[1]:
        render_policy_simulator_page()
    with tabs[2]:
        render_fairness_analysis_page()
    with tabs[3]:
        render_data_quality_page()
    with tabs[4]:
        render_model_monitoring_page()
    with tabs[5]:
        render_prediction_history_page()
    with tabs[6]:
        render_ai_analyst_page()
    with tabs[7]:
        render_reports_page()
    with tabs[8]:
        render_settings_page()


def main() -> None:
    st.set_page_config(
        page_title="CredSight AI — Credit Risk Intelligence",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()

    if "credsight_nav" not in st.session_state:
        st.session_state["credsight_nav"] = "Home"

    active_page = st.session_state["credsight_nav"]
    model_trained = is_model_trained()
    artifacts = get_cached_metrics()
    champ_row = get_champion_row(artifacts)
    meta = get_cached_metadata() or {}

    with st.sidebar:
        # Brand header
        st.markdown(
            f"""
            <div class="cs-brand">
                <div class="cs-brand-mark">
                    {get_icon_svg("ShieldCheck", size=18, color="#10B981")}
                </div>
                <div>
                    <div class="cs-brand-name">CredSight AI</div>
                    <div class="cs-brand-tag">Credit Risk Platform</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Grouped navigation buttons
        for group_label, items in NAV_GROUPS:
            st.markdown(f'<div class="cs-nav-group-label">{group_label}</div>', unsafe_allow_html=True)
            for item in items:
                is_active = active_page == item["name"]
                st.button(
                    item["name"],
                    key=f"nav_btn_{item['name']}",
                    type="primary" if is_active else "secondary",
                    on_click=_set_nav,
                    args=(item["name"],),
                    width="stretch",
                )

        # Compact live system telemetry card
        if model_trained and artifacts:
            champ_name = artifacts.get("champion_model", "Gradient Boosting")
            auc_str = f"{champ_row['ROC-AUC']:.3f}" if champ_row else "N/A"
            total_rec = meta.get("total_records", 30000)
            st.markdown(
                f"""
                <div class="cs-sidebar-status">
                    <div style="display: flex; align-items: center; font-weight: 600; color: #E5E9F0; margin-bottom: 0.4rem;">
                        <span class="cs-sidebar-dot"></span>
                        <span>Pipelines Ready</span>
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 0.73rem;">
                        <span>Champion</span>
                        <span style="color: #34D399; font-weight: 600;">{champ_name}</span>
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 0.73rem; margin-top: 0.15rem;">
                        <span>ROC-AUC</span>
                        <span class="cs-mono" style="color: #E5E9F0;">{auc_str}</span>
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 0.73rem; margin-top: 0.15rem;">
                        <span>Dataset</span>
                        <span class="cs-mono" style="color: #C0C8D4;">{total_rec:,} rows</span>
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 0.73rem; margin-top: 0.15rem;">
                        <span>Fairness Mode</span>
                        <span style="color: #C0C8D4;">{'Demo-Free' if artifacts.get('demographics_excluded') else 'Standard'}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="cs-sidebar-status">
                    <div style="font-weight: 600; color: #FBBF24; margin-bottom: 0.3rem;">Training Needed</div>
                    <div style="font-size: 0.73rem;">Open <strong>ML Intelligence</strong> &rarr; Training &amp; Registry to train models.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Page Routing
    if active_page == "Home":
        render_landing_page()
    else:
        meta_page = PAGE_META.get(active_page, {"icon": "LayoutDashboard", "subtitle": "Credit Risk Analytics"})
        render_page_header(
            title=active_page,
            subtitle=meta_page["subtitle"],
            icon_name=meta_page["icon"],
            is_live=model_trained,
            badge_text="Live Pipeline · UCI ID 350" if model_trained else "Dataset Connected",
        )

        if active_page == "Credit Assessment":
            render_prediction_page()
        elif active_page == "Analytics Dashboard":
            render_overview_page()
        elif active_page == "ML Intelligence":
            render_model_analytics_page()
        elif active_page == "Data Explorer":
            render_dataset_explorer_page()
        elif active_page == "Explainable AI":
            render_explainability_page()
        elif active_page == "Tools & Governance":
            _render_tools_governance_hub()


if __name__ == "__main__":
    main()
