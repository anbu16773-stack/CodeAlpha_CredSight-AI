"""Interactive Credit Assessment & Batch Scoring dashboard for CredSight AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.charts import RISK_COLORS, _apply_clean_layout, build_risk_gauge_chart
from src.data_loader import FEATURE_COLUMNS
from src.explainability import build_contribution_waterfall_chart
from src.icons import get_icon_svg
from src.predict import is_model_trained, predict_batch_dataframe, predict_single_applicant
from src.services import (
    get_available_model_names,
    get_cached_metrics,
    get_cached_model,
    get_held_out_test_split,
)
from src.styles import render_info_banner, render_kpi_card, render_mock_banner, render_stat_rows

STATUS_OPTIONS: dict[int, str] = {
    -2: "No consumption (-2)",
    -1: "Paid in full (-1)",
    0: "Revolving credit (0)",
    1: "1 month delay (1)",
    2: "2 months delay (2)",
    3: "3 months delay (3)",
    4: "4 months delay (4)",
    5: "5 months delay (5)",
    6: "6 months delay (6)",
    7: "7 months delay (7)",
    8: "8 months delay (8)",
}

PRESET_PROFILES: dict[str, dict[str, float | int]] = {
    "Low Risk Profile": {
        "limit_bal": 300000.0, "age": 38, "sex": 2, "education": 1, "marriage": 1,
        "pay_1": -1, "pay_2": -1, "pay_3": -1, "pay_4": -1, "pay_5": -1, "pay_6": -1,
        "bill_amt1": 18000.0, "bill_amt2": 15000.0, "bill_amt3": 14000.0,
        "bill_amt4": 12000.0, "bill_amt5": 11000.0, "bill_amt6": 10000.0,
        "pay_amt1": 18000.0, "pay_amt2": 15000.0, "pay_amt3": 14000.0,
        "pay_amt4": 12000.0, "pay_amt5": 11000.0, "pay_amt6": 10000.0,
    },
    "Moderate / Revolving Profile": {
        "limit_bal": 140000.0, "age": 34, "sex": 1, "education": 2, "marriage": 2,
        "pay_1": 0, "pay_2": 0, "pay_3": 0, "pay_4": 0, "pay_5": 0, "pay_6": 0,
        "bill_amt1": 65000.0, "bill_amt2": 62000.0, "bill_amt3": 58000.0,
        "bill_amt4": 54000.0, "bill_amt5": 50000.0, "bill_amt6": 46000.0,
        "pay_amt1": 3500.0, "pay_amt2": 3200.0, "pay_amt3": 3000.0,
        "pay_amt4": 2800.0, "pay_amt5": 2500.0, "pay_amt6": 2500.0,
    },
    "High Risk Profile": {
        "limit_bal": 50000.0, "age": 27, "sex": 1, "education": 3, "marriage": 2,
        "pay_1": 2, "pay_2": 2, "pay_3": 1, "pay_4": 0, "pay_5": 0, "pay_6": 0,
        "bill_amt1": 48000.0, "bill_amt2": 46000.0, "bill_amt3": 44000.0,
        "bill_amt4": 42000.0, "bill_amt5": 40000.0, "bill_amt6": 38000.0,
        "pay_amt1": 1500.0, "pay_amt2": 1200.0, "pay_amt3": 1000.0,
        "pay_amt4": 1000.0, "pay_amt5": 1000.0, "pay_amt6": 1000.0,
    },
}


def _apply_preset(values: dict[str, float | int]) -> None:
    for k, v in values.items():
        st.session_state[f"assess_{k}"] = v


def _init_form_defaults() -> None:
    defaults = PRESET_PROFILES["Moderate / Revolving Profile"]
    for k, v in defaults.items():
        if f"assess_{k}" not in st.session_state:
            st.session_state[f"assess_{k}"] = v


def render_prediction_page() -> None:
    """Render the redesigned Credit Assessment & Batch Scoring platform."""
    if not is_model_trained():
        render_mock_banner(
            "Models Not Trained Yet",
            "Navigate to ML Intelligence → Training & Registry to train and serialize model pipelines.",
        )
        return

    artifacts = get_cached_metrics() or {}
    champ_model = artifacts.get("champion_model", "Gradient Boosting")
    model_names = get_available_model_names(artifacts) or [champ_model]
    default_idx = model_names.index(champ_model) if champ_model in model_names else 0

    _init_form_defaults()

    render_info_banner(
        "Real-Time Credit Risk Assessment",
        "Inputs strictly match the 23 explanatory variables of the trained UCI Default of Credit Card Clients (ID: 350) models. "
        "Fields not present in the dataset (such as annual income or employment length) are intentionally omitted to avoid fabricated features.",
        icon_name="ShieldCheck",
    )

    tab_single, tab_batch = st.tabs(["Single Applicant Assessment", "Batch Portfolio Scoring"])

    # =====================================================
    # TAB 1: SINGLE APPLICANT ASSESSMENT
    # =====================================================
    with tab_single:
        # Quick controls bar: Model selector + Presets
        ctrl_col, p_col1, p_col2, p_col3, p_col4 = st.columns([1.6, 1, 1, 1, 1])
        with ctrl_col:
            selected_model = st.selectbox(
                "Scoring Model Pipeline",
                options=model_names,
                index=default_idx,
                key="assess_model_selector",
            )
        with p_col1:
            st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
            if st.button("Low Risk Preset", key="preset_low", width="stretch"):
                _apply_preset(PRESET_PROFILES["Low Risk Profile"])
                st.rerun()
        with p_col2:
            st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
            if st.button("Moderate Preset", key="preset_mod", width="stretch"):
                _apply_preset(PRESET_PROFILES["Moderate / Revolving Profile"])
                st.rerun()
        with p_col3:
            st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
            if st.button("High Risk Preset", key="preset_high", width="stretch"):
                _apply_preset(PRESET_PROFILES["High Risk Profile"])
                st.rerun()
        with p_col4:
            st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
            if st.button("Random Test Row", key="preset_rand", width="stretch"):
                X_test, _ = get_held_out_test_split()
                row = X_test.sample(1).iloc[0]
                _apply_preset({col: (int(row[col]) if col in ("age", "sex", "education", "marriage", "pay_1", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6") else float(row[col])) for col in FEATURE_COLUMNS})
                st.rerun()

        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

        col_form, col_res = st.columns([1.08, 1.05], gap="large")

        with col_form:
            with st.form("credsight_assessment_form"):
                st.markdown(
                    """
                    <div style="font-size: 0.98rem; font-weight: 700; color: #E5E9F0; margin-bottom: 0.15rem;">
                        Applicant Financial Inputs
                    </div>
                    <div style="font-size: 0.77rem; color: #94A0B2; margin-bottom: 0.9rem;">
                        Exact 23 UCI Credit Card schema features (monetary amounts in NT$).
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Section A: Profile & Credit Limit
                customer_id = st.text_input("Applicant Reference ID (Audit Log)", value="CUS-APPLICANT", max_chars=32)

                r1, r2 = st.columns(2)
                with r1:
                    limit_bal = st.number_input(
                        "Credit Limit (limit_bal, NT$)",
                        min_value=10000.0,
                        max_value=2000000.0,
                        value=float(st.session_state["assess_limit_bal"]),
                        step=10000.0,
                    )
                    age = st.number_input(
                        "Age (age, years)",
                        min_value=18,
                        max_value=95,
                        value=int(st.session_state["assess_age"]),
                        step=1,
                    )
                    sex_val = int(st.session_state["assess_sex"])
                    sex_idx = 0 if sex_val == 1 else 1
                    sex = st.selectbox(
                        "Gender (sex)",
                        options=[1, 2],
                        index=sex_idx,
                        format_func=lambda x: "Male (1)" if x == 1 else "Female (2)",
                    )

                with r2:
                    edu_opts = [1, 2, 3, 4, 5, 6, 0]
                    edu_labels = {
                        1: "Graduate School (1)",
                        2: "University (2)",
                        3: "High School (3)",
                        4: "Others (4)",
                        5: "Unknown (5)",
                        6: "Unknown (6)",
                        0: "Unspecified (0)",
                    }
                    edu_cur = int(st.session_state["assess_education"])
                    education = st.selectbox(
                        "Education (education)",
                        options=edu_opts,
                        index=edu_opts.index(edu_cur) if edu_cur in edu_opts else 1,
                        format_func=lambda x: edu_labels[x],
                    )
                    mar_opts = [1, 2, 3, 0]
                    mar_labels = {1: "Married (1)", 2: "Single (2)", 3: "Others (3)", 0: "Unspecified (0)"}
                    mar_cur = int(st.session_state["assess_marriage"])
                    marriage = st.selectbox(
                        "Marital Status (marriage)",
                        options=mar_opts,
                        index=mar_opts.index(mar_cur) if mar_cur in mar_opts else 1,
                        format_func=lambda x: mar_labels[x],
                    )
                    threshold = st.slider(
                        "Decision Threshold (τ)",
                        min_value=0.15,
                        max_value=0.85,
                        value=0.50,
                        step=0.05,
                        help="Predicted default probability ≥ τ flags the applicant as High Risk.",
                    )

                # Section B: 6-Month Repayment Status
                st.markdown(
                    "<div style='font-size: 0.8rem; font-weight: 600; color: #C0C8D4; margin: 0.9rem 0 0.25rem;'>Repayment Status History (Apr – Sep)</div>",
                    unsafe_allow_html=True,
                )
                status_keys = list(STATUS_OPTIONS.keys())
                ps1, ps2, ps3 = st.columns(3)
                with ps1:
                    pay_1 = st.selectbox("Sep (pay_1)", status_keys, index=status_keys.index(max(-2, min(8, int(st.session_state["assess_pay_1"])))), format_func=lambda x: STATUS_OPTIONS[x])
                    pay_2 = st.selectbox("Aug (pay_2)", status_keys, index=status_keys.index(max(-2, min(8, int(st.session_state["assess_pay_2"])))), format_func=lambda x: STATUS_OPTIONS[x])
                with ps2:
                    pay_3 = st.selectbox("Jul (pay_3)", status_keys, index=status_keys.index(max(-2, min(8, int(st.session_state["assess_pay_3"])))), format_func=lambda x: STATUS_OPTIONS[x])
                    pay_4 = st.selectbox("Jun (pay_4)", status_keys, index=status_keys.index(max(-2, min(8, int(st.session_state["assess_pay_4"])))), format_func=lambda x: STATUS_OPTIONS[x])
                with ps3:
                    pay_5 = st.selectbox("May (pay_5)", status_keys, index=status_keys.index(max(-2, min(8, int(st.session_state["assess_pay_5"])))), format_func=lambda x: STATUS_OPTIONS[x])
                    pay_6 = st.selectbox("Apr (pay_6)", status_keys, index=status_keys.index(max(-2, min(8, int(st.session_state["assess_pay_6"])))), format_func=lambda x: STATUS_OPTIONS[x])

                # Section C: Bill Statements & Payments
                with st.expander("6-Month Bill Statements & Previous Payments (NT$)", expanded=True):
                    bc1, bc2 = st.columns(2)
                    with bc1:
                        st.caption("Billed Statement Amounts")
                        bill_amt1 = st.number_input("Bill Sep (bill_amt1)", value=float(st.session_state["assess_bill_amt1"]), step=2000.0)
                        bill_amt2 = st.number_input("Bill Aug (bill_amt2)", value=float(st.session_state["assess_bill_amt2"]), step=2000.0)
                        bill_amt3 = st.number_input("Bill Jul (bill_amt3)", value=float(st.session_state["assess_bill_amt3"]), step=2000.0)
                        bill_amt4 = st.number_input("Bill Jun (bill_amt4)", value=float(st.session_state["assess_bill_amt4"]), step=2000.0)
                        bill_amt5 = st.number_input("Bill May (bill_amt5)", value=float(st.session_state["assess_bill_amt5"]), step=2000.0)
                        bill_amt6 = st.number_input("Bill Apr (bill_amt6)", value=float(st.session_state["assess_bill_amt6"]), step=2000.0)
                    with bc2:
                        st.caption("Previous Payments Made")
                        pay_amt1 = st.number_input("Paid Sep (pay_amt1)", min_value=0.0, value=float(st.session_state["assess_pay_amt1"]), step=1000.0)
                        pay_amt2 = st.number_input("Paid Aug (pay_amt2)", min_value=0.0, value=float(st.session_state["assess_pay_amt2"]), step=1000.0)
                        pay_amt3 = st.number_input("Paid Jul (pay_amt3)", min_value=0.0, value=float(st.session_state["assess_pay_amt3"]), step=1000.0)
                        pay_amt4 = st.number_input("Paid Jun (pay_amt4)", min_value=0.0, value=float(st.session_state["assess_pay_amt4"]), step=1000.0)
                        pay_amt5 = st.number_input("Paid May (pay_amt5)", min_value=0.0, value=float(st.session_state["assess_pay_amt5"]), step=1000.0)
                        pay_amt6 = st.number_input("Paid Apr (pay_amt6)", min_value=0.0, value=float(st.session_state["assess_pay_amt6"]), step=1000.0)

                submitted = st.form_submit_button("Run Credit Risk Assessment", type="primary", width="stretch")

        if submitted:
            applicant_dict = {
                "customer_id": customer_id.strip() or "CUS-APPLICANT",
                "limit_bal": float(limit_bal),
                "sex": int(sex),
                "education": int(education),
                "marriage": int(marriage),
                "age": int(age),
                "pay_1": int(pay_1), "pay_2": int(pay_2), "pay_3": int(pay_3),
                "pay_4": int(pay_4), "pay_5": int(pay_5), "pay_6": int(pay_6),
                "bill_amt1": float(bill_amt1), "bill_amt2": float(bill_amt2), "bill_amt3": float(bill_amt3),
                "bill_amt4": float(bill_amt4), "bill_amt5": float(bill_amt5), "bill_amt6": float(bill_amt6),
                "pay_amt1": float(pay_amt1), "pay_amt2": float(pay_amt2), "pay_amt3": float(pay_amt3),
                "pay_amt4": float(pay_amt4), "pay_amt5": float(pay_amt5), "pay_amt6": float(pay_amt6),
            }
            for col in FEATURE_COLUMNS:
                st.session_state[f"assess_{col}"] = applicant_dict[col]

            with st.spinner(f"Scoring applicant with {selected_model} & computing local explanation..."):
                try:
                    pipe = get_cached_model(selected_model)
                    result = predict_single_applicant(
                        applicant_dict,
                        threshold=threshold,
                        model_name=selected_model,
                        log_to_history=True,
                        pipeline=pipe,
                    )
                    st.session_state["uci_prediction"] = result
                    st.session_state["uci_last_applicant"] = applicant_dict
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

        # Results Panel
        with col_res:
            pred = st.session_state.get("uci_prediction")
            if not pred:
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div style="text-align: center; padding: 5rem 1.5rem; color: #94A0B2;">
                            <div style="margin-bottom: 0.9rem;">
                                {get_icon_svg("Gauge", size=44, color="#32394A")}
                            </div>
                            <div style="font-size: 1.05rem; font-weight: 700; color: #E5E9F0;">Awaiting Applicant Input</div>
                            <div style="font-size: 0.82rem; margin-top: 0.4rem; max-width: 320px; margin-left: auto; margin-right: auto; line-height: 1.5;">
                                Load a preset or enter the 23 UCI credit parameters, then click
                                <strong style="color: #10B981;">Run Credit Risk Assessment</strong>.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                risk_tier = pred["risk_tier"]
                badge_cls = pred["badge_class"]
                icon_tag = "ShieldCheck" if badge_cls == "low" else "ShieldAlert"
                eng = pred.get("engineered_metrics", {})

                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.4rem;">
                            <div>
                                <div style="font-size: 0.68rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #6B778C;">Assessment Result &middot; {pred.get('prediction_id') or 'Live'}</div>
                                <div style="font-size: 0.9rem; font-weight: 600; color: #C0C8D4;">Model: <span style="color: #E5E9F0;">{pred['model_used']}</span></div>
                            </div>
                            <span class="risk-pill {badge_cls}">
                                {get_icon_svg(icon_tag, size=13)}
                                <span>{risk_tier}</span>
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.plotly_chart(
                        build_risk_gauge_chart(pred["credit_score"], risk_tier, is_live=True),
                        width="stretch",
                    )

                    pm1, pm2, pm3 = st.columns(3)
                    pm1.metric("Default Prob.", f"{pred['default_probability']:.2f}%")
                    pm2.metric("Creditworthiness", f"{pred['creditworthiness_probability']:.2f}%")
                    pm3.metric("Decision Cutoff", f"{pred['threshold_used']:.2f}")

                # Financial Indicators Card
                with st.container(border=True):
                    st.markdown(
                        "<div style='font-size: 0.86rem; font-weight: 700; color: #E5E9F0; margin-bottom: 0.45rem;'>Derived Financial Indicators (6 Months)</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        render_stat_rows(
                            [
                                ("Credit Utilization Proxy", f"{eng.get('credit_util_pct', pred['utilization_pct']):.1f}%"),
                                ("Cumulative Pay-to-Bill Ratio", f"{eng.get('pay_to_bill_pct', 0.0):.1f}%"),
                                ("Delayed Months (of 6)", f"{eng.get('months_delayed', 0)} mo (worst: {eng.get('max_delay', 0)})"),
                                ("Avg Monthly Statement", f"NT$ {eng.get('avg_bill_amt', 0):,.0f}"),
                                ("Avg Monthly Payment", f"NT$ {eng.get('avg_pay_amt', 0):,.0f}"),
                            ]
                        ),
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        "<div style='font-size: 0.82rem; font-weight: 700; color: #E5E9F0; margin: 0.85rem 0 0.35rem;'>Risk Assessment Summary</div>",
                        unsafe_allow_html=True,
                    )
                    for item in pred["insights"]:
                        st.markdown(
                            f"<div style='font-size: 0.79rem; color: #94A0B2; margin-bottom: 0.25rem;'>&bull; {item}</div>",
                            unsafe_allow_html=True,
                        )

        # Full-width Visual Explanation below form + result
        if pred and pred.get("explanation"):
            st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.plotly_chart(
                    build_contribution_waterfall_chart(pred["explanation"], height=350),
                    width="stretch",
                )
                st.caption(
                    "Credit Score Proxy is a linear mapping: `round(850 - 550 × P(default))`. "
                    "Feature attributions describe how this trained model reached its prediction, not causal guarantees."
                )

    # =====================================================
    # TAB 2: BATCH PORTFOLIO SCORING
    # =====================================================
    with tab_batch:
        b_ctrl1, b_ctrl2 = st.columns([1.4, 1])
        with b_ctrl1:
            batch_model = st.selectbox("Batch Scoring Model", options=model_names, index=default_idx, key="batch_model_sel")
        with b_ctrl2:
            batch_thresh = st.slider("Batch Decision Threshold (τ)", 0.10, 0.90, 0.50, 0.05, key="batch_thresh_sel")

        with st.container(border=True):
            uploaded = st.file_uploader(
                "Upload CSV Portfolio File (23 UCI features)",
                type=["csv"],
                key="assess_batch_uploader",
            )
            if uploaded is None:
                st.caption("Missing columns are automatically imputed using the pipeline's training medians.")
                template_df = pd.DataFrame(
                    [
                        {"customer_id": "CUS-1001", **PRESET_PROFILES["Low Risk Profile"]},
                        {"customer_id": "CUS-1002", **PRESET_PROFILES["Moderate / Revolving Profile"]},
                        {"customer_id": "CUS-1003", **PRESET_PROFILES["High Risk Profile"]},
                    ]
                )
                st.download_button(
                    label="Download Sample CSV Template",
                    data=template_df.to_csv(index=False).encode("utf-8"),
                    file_name="credsight_batch_template.csv",
                    mime="text/csv",
                )
            else:
                try:
                    raw_df = pd.read_csv(uploaded)
                except Exception as e:
                    st.error(f"Could not read CSV file: {e}")
                    return

                matched = [c for c in FEATURE_COLUMNS if c in raw_df.columns]
                missing = [c for c in FEATURE_COLUMNS if c not in raw_df.columns]
                st.markdown(f"**Rows:** `{len(raw_df):,}` &nbsp;|&nbsp; **Matched Features:** `{len(matched)} / {len(FEATURE_COLUMNS)}`")
                if missing:
                    st.warning(f"Missing {len(missing)} feature column(s) — pipeline median imputation will be applied.")

                if st.button("Score Portfolio Batch", type="primary", key="run_batch_btn"):
                    with st.spinner(f"Scoring {len(raw_df):,} records with {batch_model}..."):
                        pipe = get_cached_model(batch_model)
                        scored = predict_batch_dataframe(raw_df, threshold=batch_thresh, model_name=batch_model, pipeline=pipe)

                    high_n = int((scored["risk_classification"] == "High Risk").sum())
                    mod_n = int((scored["risk_classification"] == "Moderate Risk").sum())
                    low_n = int((scored["risk_classification"] == "Low Risk").sum())

                    bk1, bk2, bk3, bk4 = st.columns(4)
                    with bk1:
                        render_kpi_card("Scored Accounts", f"{len(scored):,}", batch_model, "UsersRound", "silver")
                    with bk2:
                        render_kpi_card("Low Risk", f"{low_n:,}", f"{low_n/len(scored)*100:.1f}%", "ShieldCheck", "emerald")
                    with bk3:
                        render_kpi_card("Moderate Risk", f"{mod_n:,}", f"{mod_n/len(scored)*100:.1f}%", "Activity", "amber")
                    with bk4:
                        render_kpi_card("High Risk", f"{high_n:,}", f"{high_n/len(scored)*100:.1f}%", "ShieldAlert", "crimson")

                    counts = scored["risk_classification"].value_counts().reset_index()
                    counts.columns = ["Risk Category", "Count"]
                    fig_b = px.bar(
                        counts, x="Risk Category", y="Count", color="Risk Category",
                        color_discrete_map=RISK_COLORS, text_auto=True,
                    )
                    fig_b.update_layout(showlegend=False)
                    st.plotly_chart(_apply_clean_layout(fig_b, "Batch Risk Distribution", height=290), width="stretch")

                    st.dataframe(scored.head(100), width="stretch", hide_index=True)
                    st.download_button(
                        label="Download Scored Portfolio (.csv)",
                        data=scored.to_csv(index=False).encode("utf-8"),
                        file_name="credsight_scored_portfolio.csv",
                        mime="text/csv",
                        type="primary",
                    )
