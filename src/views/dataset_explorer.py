"""Interactive Data Explorer for CredSight AI backed by the real UCI ID 350 dataset."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.charts import GRID_COLOR, _apply_clean_layout, build_correlation_heatmap
from src.data_loader import DATA_DICTIONARY, FEATURE_COLUMNS
from src.feature_engineering import ENGINEERED_FEATURE_NAMES, engineer_credit_card_features
from src.services import get_cached_dataset
from src.styles import render_info_banner, render_kpi_card, render_mock_banner

ENGINEERED_DESCRIPTIONS: dict[str, str] = {
    "avg_bill_amt": "6-month mean statement balance across bill_amt1..6.",
    "max_bill_amt": "Peak statement balance across the 6-month observation window.",
    "total_bill_amt": "Cumulative billed charges across all 6 months.",
    "avg_pay_amt": "6-month mean payment amount across pay_amt1..6.",
    "total_pay_amt": "Cumulative payments made across all 6 months.",
    "pay_to_bill_ratio": "Total payments divided by total bills (clipped to [0, 5]; 1.0 if total bill ≤ 0).",
    "months_delayed": "Count of months with repayment delay status > 0.",
    "max_delay": "Worst repayment delay tier recorded in the past 6 months.",
    "avg_delay": "Mean repayment status across pay_1..6.",
    "credit_util_proxy": "Latest statement balance (bill_amt1) divided by credit limit (limit_bal).",
}


def render_dataset_explorer_page() -> None:
    """Render comprehensive dataset profiling, correlations, interactive charts, and grid."""
    try:
        df, meta = get_cached_dataset()
    except Exception as e:
        render_mock_banner("Dataset Unavailable", f"Error loading dataset: {e}")
        return

    render_info_banner(
        "UCI Default of Credit Card Clients (ID: 350)",
        f"Exploring {len(df):,} validated accounts with {meta['total_features']} explanatory variables + 1 binary target ('default'). "
        f"Source: {meta.get('source', 'Local Cache')}.",
        icon_name="Database",
    )

    tab_overview, tab_corr, tab_grid, tab_dict = st.tabs(
        ["Overview & Missingness", "Correlations & Distributions", "Interactive Data Grid", "Feature Dictionary"]
    )

    # =====================================================
    # TAB 1: OVERVIEW & MISSINGNESS
    # =====================================================
    with tab_overview:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Total Records", f"{meta['total_records']:,}", "Client accounts", "Database", "silver")
        with k2:
            render_kpi_card("Explanatory Features", f"{meta['total_features']}", "+10 engineered in pipeline", "Layers", "emerald")
        with k3:
            render_kpi_card("Missing Values", f"{meta['missing_values_total']}", "0.00% null cells", "CheckCircle", "emerald")
        with k4:
            render_kpi_card("Duplicate Rows", f"{meta['duplicate_rows']}", f"{meta['duplicate_rows']/len(df)*100:.2f}% of dataset", "AlertCircle", "amber")

        st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1.35])
        with c1:
            with st.container(border=True):
                t_counts = df["default"].value_counts().sort_index().reset_index()
                t_counts.columns = ["Target", "Count"]
                t_counts["Label"] = t_counts["Target"].map({0: "Non-Default (0)", 1: "Default (1)"})
                t_counts["Share (%)"] = (t_counts["Count"] / len(df) * 100.0).round(2)
                fig_cls = px.pie(
                    t_counts,
                    names="Label",
                    values="Count",
                    hole=0.68,
                    color="Label",
                    color_discrete_map={"Non-Default (0)": "#10B981", "Default (1)": "#F43F5E"},
                )
                fig_cls.update_traces(
                    textposition="outside",
                    textinfo="percent+label",
                    textfont=dict(size=11, color="#C0C8D4"),
                    marker=dict(line=dict(color="#13161D", width=2)),
                )
                fig_cls.update_layout(showlegend=False)
                st.plotly_chart(_apply_clean_layout(fig_cls, "Target Class Distribution", height=300), width="stretch")
                st.dataframe(t_counts[["Target", "Label", "Count", "Share (%)"]], width="stretch", hide_index=True)

        with c2:
            with st.container(border=True):
                st.markdown(
                    "<div style='font-size: 0.94rem; font-weight: 700; color: #E5E9F0; margin-bottom: 0.5rem;'>Missing Value & Schema Audit</div>",
                    unsafe_allow_html=True,
                )
                audit_rows = []
                for col in df.columns:
                    s = df[col]
                    audit_rows.append(
                        {
                            "Column": col,
                            "Dtype": str(s.dtype),
                            "Non-Null": int(s.notna().sum()),
                            "Missing": int(s.isna().sum()),
                            "Missing %": f"{s.isna().mean()*100:.2f}%",
                            "Unique": int(s.nunique()),
                            "Min": round(float(s.min()), 1),
                            "Median": round(float(s.median()), 1),
                            "Max": round(float(s.max()), 1),
                        }
                    )
                st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True, height=405)

        with st.container(border=True):
            st.markdown(
                "<div style='font-size: 0.94rem; font-weight: 700; color: #E5E9F0; margin-bottom: 0.4rem;'>Descriptive Statistics (Key Financial Columns)</div>",
                unsafe_allow_html=True,
            )
            stats_cols = ["limit_bal", "age", "pay_1", "bill_amt1", "bill_amt2", "pay_amt1", "pay_amt2"]
            st.dataframe(
                df[stats_cols].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2),
                width="stretch",
            )

    # =====================================================
    # TAB 2: CORRELATIONS & DISTRIBUTIONS
    # =====================================================
    with tab_corr:
        include_eng = st.checkbox(
            "Include 10 engineered financial ratio features",
            value=False,
            key="explorer_include_eng",
        )
        work_df = engineer_credit_card_features(df) if include_eng else df.copy()
        work_df["Outcome"] = work_df["default"].map({0: "Non-Default", 1: "Default"})

        corr_cols = (
            ["limit_bal", "age", "pay_1", "pay_2", "pay_3", "bill_amt1", "pay_amt1"]
            + ENGINEERED_FEATURE_NAMES
            + ["default"]
            if include_eng
            else FEATURE_COLUMNS + ["default"]
        )

        with st.container(border=True):
            st.plotly_chart(
                build_correlation_heatmap(
                    work_df,
                    corr_cols,
                    title="Pearson Correlation Heatmap (Raw + Engineered)" if include_eng else "Pearson Correlation Heatmap (All 23 Features + Target)",
                    height=560,
                ),
                width="stretch",
            )

        # Interactive feature explorer
        with st.container(border=True):
            fc1, fc2, fc3 = st.columns([1.4, 1, 1])
            selectable_features = [c for c in work_df.columns if c not in ("default", "Outcome")]
            with fc1:
                chosen_feat = st.selectbox("Explore Feature Distribution", options=selectable_features, index=0, key="explorer_feat_sel")
            with fc2:
                chart_type = st.selectbox("Chart Type", options=["Histogram (Overlay)", "Box Plot by Outcome"], key="explorer_chart_type")
            with fc3:
                clip_outliers = st.checkbox("Clip extreme 1% tails", value=True, key="explorer_clip")

            plot_df = work_df[[chosen_feat, "Outcome", "default"]].copy()
            if clip_outliers:
                lo, hi = plot_df[chosen_feat].quantile(0.01), plot_df[chosen_feat].quantile(0.99)
                if hi > lo:
                    plot_df = plot_df[plot_df[chosen_feat].between(lo, hi)]

            if chart_type.startswith("Histogram"):
                fig_d = px.histogram(
                    plot_df,
                    x=chosen_feat,
                    color="Outcome",
                    nbins=32,
                    barmode="overlay",
                    opacity=0.72,
                    color_discrete_map={"Non-Default": "#10B981", "Default": "#F43F5E"},
                )
            else:
                fig_d = px.box(
                    plot_df,
                    x="Outcome",
                    y=chosen_feat,
                    color="Outcome",
                    color_discrete_map={"Non-Default": "#10B981", "Default": "#F43F5E"},
                )
            fig_d.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
            fig_d.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
            fig_d.update_layout(legend=dict(orientation="h", y=1.12, x=0, title=dict(text="")))
            st.plotly_chart(_apply_clean_layout(fig_d, f"Distribution of {chosen_feat} by Default Outcome", height=360), width="stretch")

    # =====================================================
    # TAB 3: INTERACTIVE DATA GRID
    # =====================================================
    with tab_grid:
        with st.container(border=True):
            f1, f2, f3 = st.columns([1.6, 1, 1])
            with f1:
                col_selection = st.multiselect(
                    "Columns to Display",
                    options=list(df.columns),
                    default=["limit_bal", "sex", "education", "age", "pay_1", "bill_amt1", "pay_amt1", "default"],
                    key="explorer_col_multi",
                )
            with f2:
                default_filter = st.selectbox(
                    "Target Filter",
                    options=["All Accounts", "Non-Default (0)", "Default (1)"],
                    key="explorer_target_filter",
                )
            with f3:
                limit_range = st.slider(
                    "Credit Limit Range (NT$)",
                    min_value=int(df["limit_bal"].min()),
                    max_value=int(df["limit_bal"].max()),
                    value=(int(df["limit_bal"].min()), int(df["limit_bal"].max())),
                    step=10000,
                    key="explorer_limit_range",
                )

            filtered_df = df[df["limit_bal"].between(limit_range[0], limit_range[1])]
            if default_filter == "Non-Default (0)":
                filtered_df = filtered_df[filtered_df["default"] == 0]
            elif default_filter == "Default (1)":
                filtered_df = filtered_df[filtered_df["default"] == 1]

            display_cols = col_selection if col_selection else list(df.columns)
            page_size = 25
            total_pages = max(1, (len(filtered_df) - 1) // page_size + 1)

            pg1, pg2, pg3 = st.columns([1, 2.5, 1.3])
            with pg1:
                page_idx = st.number_input("Page", min_value=1, max_value=total_pages, value=1, key="explorer_page_idx")
            with pg2:
                st.markdown(
                    f"<div style='padding-top: 1.85rem; font-size: 0.82rem; color: #94A0B2;'>"
                    f"Showing page <b>{page_idx}</b> of <b>{total_pages:,}</b> ({len(filtered_df):,} matching accounts)</div>",
                    unsafe_allow_html=True,
                )
            with pg3:
                st.markdown("<div style='height: 1.45rem;'></div>", unsafe_allow_html=True)
                st.download_button(
                    label="Export Filtered CSV",
                    data=filtered_df[display_cols].to_csv(index=False).encode("utf-8"),
                    file_name="uci_credit_card_filtered.csv",
                    mime="text/csv",
                    width="stretch",
                )

            start_idx = (page_idx - 1) * page_size
            st.dataframe(filtered_df[display_cols].iloc[start_idx : start_idx + page_size], width="stretch", height=440)

    # =====================================================
    # TAB 4: FEATURE DICTIONARY
    # =====================================================
    with tab_dict:
        with st.container(border=True):
            st.markdown(
                "<div style='font-size: 0.94rem; font-weight: 700; color: #E5E9F0; margin-bottom: 0.45rem;'>Official UCI ID 350 Raw Features (23 + Target)</div>",
                unsafe_allow_html=True,
            )
            dict_rows = [
                {
                    "Variable": var,
                    "Label": info["label"],
                    "Type": info["type"],
                    "Description": info["description"],
                }
                for var, info in DATA_DICTIONARY.items()
            ]
            st.dataframe(pd.DataFrame(dict_rows), width="stretch", hide_index=True)

        with st.container(border=True):
            st.markdown(
                "<div style='font-size: 0.94rem; font-weight: 700; color: #E5E9F0; margin-bottom: 0.45rem;'>Pipeline-Engineered Financial Ratios (10 Features)</div>",
                unsafe_allow_html=True,
            )
            eng_rows = [
                {"Engineered Feature": feat, "Definition": desc}
                for feat, desc in ENGINEERED_DESCRIPTIONS.items()
            ]
            st.dataframe(pd.DataFrame(eng_rows), width="stretch", hide_index=True)
