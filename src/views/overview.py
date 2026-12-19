"""Analytics Dashboard powered by the real UCI Credit Card Default dataset."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.charts import GRID_COLOR, MONO_FAMILY, _apply_clean_layout, build_model_comparison_chart
from src.feature_engineering import engineer_credit_card_features
from src.services import get_cached_dataset, get_cached_metrics, get_champion_row
from src.styles import render_info_banner, render_kpi_card, render_mock_banner, render_section_title


def render_overview_page() -> None:
    """Render the Analytics Dashboard using real data loaded from dataset/processed/."""
    try:
        df, meta = get_cached_dataset()
    except Exception as e:
        render_mock_banner("Dataset Not Loaded", f"Could not load UCI dataset: {e}")
        return

    artifacts = get_cached_metrics()
    champ_row = get_champion_row(artifacts)
    champ_model = artifacts.get("champion_model", "Not Trained") if artifacts else "Not Trained"
    champ_auc = f"{champ_row['ROC-AUC']:.3f}" if champ_row else "N/A"

    total_records = len(df)
    defaults = int((df["default"] == 1).sum())
    non_defaults = int((df["default"] == 0).sum())
    default_rate = (defaults / total_records) * 100.0 if total_records else 0.0
    median_limit = int(df["limit_bal"].median())

    render_info_banner(
        "Portfolio Analytics",
        f"Live aggregates across {total_records:,} UCI Credit Card Client accounts (ID: 350). "
        f"Champion Model: {champ_model} (Held-Out ROC-AUC: {champ_auc}).",
        icon_name="BarChart3",
    )

    # KPI Row (5 metrics, all mathematically verified)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Accounts", f"{total_records:,}", "UCI ID 350 records", "UsersRound", "silver")
    with k2:
        render_kpi_card("Non-Defaulted", f"{non_defaults:,}", f"{100 - default_rate:.1f}% good standing", "ShieldCheck", "emerald")
    with k3:
        render_kpi_card("Defaulted", f"{defaults:,}", f"{default_rate:.2f}% observed rate", "ShieldAlert", "crimson")
    with k4:
        render_kpi_card("Median Credit Limit", f"NT$ {median_limit:,}", f"Mean: NT$ {int(df['limit_bal'].mean()):,}", "Wallet", "silver")
    with k5:
        render_kpi_card("Champion ROC-AUC", champ_auc, champ_model, "ChartNoAxesCombined", "emerald")

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

    # Precompute engineered ratios strictly for descriptive analytics
    eng_df = engineer_credit_card_features(df)
    eng_df["Outcome"] = eng_df["default"].map({0: "Non-Default", 1: "Default"})

    # Row 1: Class Distribution & Credit Limit Distribution
    c1, c2 = st.columns([1, 1.4])
    with c1:
        with st.container(border=True):
            pie_df = pd.DataFrame(
                {"Status": ["Non-Default (0)", "Default (1)"], "Count": [non_defaults, defaults]}
            )
            fig_pie = px.pie(
                pie_df,
                names="Status",
                values="Count",
                hole=0.68,
                color="Status",
                color_discrete_map={"Non-Default (0)": "#10B981", "Default (1)": "#F43F5E"},
            )
            fig_pie.update_traces(
                textposition="outside",
                textinfo="percent+label",
                textfont=dict(size=11, color="#C0C8D4"),
                marker=dict(line=dict(color="#13161D", width=2)),
            )
            fig_pie.update_layout(showlegend=False)
            st.plotly_chart(_apply_clean_layout(fig_pie, "Credit Risk Class Distribution", height=340), width="stretch")

    with c2:
        with st.container(border=True):
            fig_limit = px.histogram(
                eng_df,
                x="limit_bal",
                color="Outcome",
                nbins=32,
                color_discrete_map={"Non-Default": "#10B981", "Default": "#F43F5E"},
                barmode="overlay",
                opacity=0.72,
            )
            fig_limit.update_xaxes(title="Credit Limit (NT$)", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
            fig_limit.update_yaxes(title="Accounts", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
            fig_limit.update_layout(legend=dict(orientation="h", y=1.12, x=0, title=dict(text="")))
            st.plotly_chart(_apply_clean_layout(fig_limit, "Credit Limit Distribution by Outcome", height=340), width="stretch")

    # Row 2: Debt / Bill Statement Distribution & Repayment Delay Default Rate
    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            bill_clip = eng_df[eng_df["bill_amt1"].between(-10000, 400000)]
            fig_bill = px.histogram(
                bill_clip,
                x="bill_amt1",
                color="Outcome",
                nbins=32,
                color_discrete_map={"Non-Default": "#10B981", "Default": "#F43F5E"},
                barmode="overlay",
                opacity=0.72,
            )
            fig_bill.update_xaxes(title="Latest Bill Statement — Sep (NT$)", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
            fig_bill.update_yaxes(title="Accounts", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
            fig_bill.update_layout(legend=dict(orientation="h", y=1.12, x=0, title=dict(text="")))
            st.plotly_chart(
                _apply_clean_layout(fig_bill, "Billed Balance (Debt Proxy) Distribution", height=340),
                width="stretch",
            )

    with c4:
        with st.container(border=True):
            delay_stats = (
                eng_df.groupby("pay_1")
                .agg(total=("default", "count"), default_rate=("default", "mean"))
                .reset_index()
            )
            delay_stats["default_rate_pct"] = (delay_stats["default_rate"] * 100.0).round(1)
            delay_stats = delay_stats[delay_stats["total"] >= 15]
            fig_delay = go.Figure(
                go.Bar(
                    x=[str(int(v)) for v in delay_stats["pay_1"]],
                    y=delay_stats["default_rate_pct"],
                    marker=dict(
                        color=[
                            "#F43F5E" if v >= 35 else ("#F59E0B" if v >= 20 else "#10B981")
                            for v in delay_stats["default_rate_pct"]
                        ],
                        line=dict(color="#13161D", width=0.8),
                    ),
                    text=[f"{v:.1f}%" for v in delay_stats["default_rate_pct"]],
                    textposition="outside",
                    textfont=dict(size=10, color="#C0C8D4", family=MONO_FAMILY),
                    customdata=delay_stats["total"],
                    hovertemplate="Status pay_1 = %{x}<br>Default Rate: %{y:.1f}%<br>Accounts: %{customdata:,}<extra></extra>",
                )
            )
            fig_delay.update_xaxes(title="September Repayment Status (pay_1: -2=No Use, -1=Paid, 0=Revolving, 1+=Delay)", gridcolor=GRID_COLOR)
            fig_delay.update_yaxes(title="Observed Default Rate (%)", range=[0, 95], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
            st.plotly_chart(_apply_clean_layout(fig_delay, "Default Rate by Latest Repayment Status", height=340), width="stretch")

    # Row 3: High-Risk vs Low-Risk Profile Comparison
    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
    render_section_title(
        "Segment Comparison",
        "Defaulted vs. Non-Defaulted Financial Profiles",
        "Empirical mean and median differences across key credit behavior indicators.",
    )

    profile_cols = [
        ("limit_bal", "Credit Limit (NT$)"),
        ("avg_bill_amt", "6M Avg Bill Statement (NT$)"),
        ("avg_pay_amt", "6M Avg Payment (NT$)"),
        ("credit_util_proxy", "Credit Utilization Proxy"),
        ("pay_to_bill_ratio", "Pay-to-Bill Ratio"),
        ("months_delayed", "Delayed Months (of 6)"),
        ("age", "Age (Years)"),
    ]
    prof_rows = []
    non_def = eng_df[eng_df["default"] == 0]
    yes_def = eng_df[eng_df["default"] == 1]
    for col_name, label in profile_cols:
        nd_mean = float(non_def[col_name].mean())
        df_mean = float(yes_def[col_name].mean())
        if col_name in ("credit_util_proxy", "pay_to_bill_ratio"):
            fmt = lambda v: f"{v*100:.1f}%"
        elif col_name in ("limit_bal", "avg_bill_amt", "avg_pay_amt"):
            fmt = lambda v: f"NT$ {v:,.0f}"
        else:
            fmt = lambda v: f"{v:.2f}"
        diff_pct = ((df_mean - nd_mean) / max(abs(nd_mean), 1e-6)) * 100.0
        prof_rows.append(
            {
                "Financial Indicator": label,
                "Non-Default (Mean)": fmt(nd_mean),
                "Default (Mean)": fmt(df_mean),
                "Relative Delta": f"{diff_pct:+.1f}%",
            }
        )

    p_left, p_right = st.columns([1.25, 1])
    with p_left:
        with st.container(border=True):
            st.dataframe(pd.DataFrame(prof_rows), width="stretch", hide_index=True)

    with p_right:
        with st.container(border=True):
            age_df = eng_df.copy()
            age_df["Age Cohort"] = pd.cut(
                age_df["age"],
                bins=[20, 29, 39, 49, 59, 85],
                labels=["21–29", "30–39", "40–49", "50–59", "60+"],
            )
            age_stats = age_df.groupby("Age Cohort", observed=True)["default"].mean().reset_index()
            age_stats["Default Rate (%)"] = (age_stats["default"] * 100.0).round(1)
            fig_age = px.bar(
                age_stats,
                x="Age Cohort",
                y="Default Rate (%)",
                text_auto=".1f",
                color_discrete_sequence=["#C0C8D4"],
            )
            fig_age.update_traces(
                marker=dict(color="#10B981", line=dict(color="#13161D", width=0.8)),
                textfont=dict(size=10.5, family=MONO_FAMILY, color="#E5E9F0"),
                textposition="outside",
            )
            fig_age.update_yaxes(range=[0, max(age_stats["Default Rate (%)"].max() * 1.25, 30)], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
            fig_age.update_xaxes(title="Age Group (Years)", gridcolor=GRID_COLOR)
            st.plotly_chart(_apply_clean_layout(fig_age, "Default Rate by Age Cohort", height=292), width="stretch")

    # Model performance summary strip
    if artifacts and artifacts.get("comparison_table"):
        with st.container(border=True):
            metrics_df = pd.DataFrame(artifacts["comparison_table"])
            st.plotly_chart(build_model_comparison_chart(metrics_df, is_live=True, height=340), width="stretch")
