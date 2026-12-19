"""Explainable AI (XAI) engine for CredSight AI.

Mathematically faithful model explanations verified against actual saved pipelines:
- Decision Tree / Random Forest: SHAP TreeExplainer in **probability space**
  (`base_value + sum(SHAP) == P(default)`).
- Gradient Boosting: SHAP TreeExplainer in **log-odds margin space**
  (`sigmoid(base_value + sum(SHAP)) == P(default)`).
- Logistic Regression: Exact additive **linear log-odds attribution**
  (`coef_i * x_i_scaled`, `sigmoid(intercept + sum(contrib)) == P(default)`).

Never mislabels log-odds values as probability percentage points and never invents explanations.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.data_loader import FEATURE_COLUMNS
from src.train import load_champion_model

# Human-readable labels for raw and engineered model features
FEATURE_LABELS: dict[str, str] = {
    "limit_bal": "Credit Limit (NT$)",
    "sex": "Gender",
    "education": "Education Level",
    "marriage": "Marital Status",
    "age": "Age (Years)",
    "pay_1": "Repayment Status (Sep)",
    "pay_2": "Repayment Status (Aug)",
    "pay_3": "Repayment Status (Jul)",
    "pay_4": "Repayment Status (Jun)",
    "pay_5": "Repayment Status (May)",
    "pay_6": "Repayment Status (Apr)",
    "bill_amt1": "Bill Statement (Sep)",
    "bill_amt2": "Bill Statement (Aug)",
    "bill_amt3": "Bill Statement (Jul)",
    "bill_amt4": "Bill Statement (Jun)",
    "bill_amt5": "Bill Statement (May)",
    "bill_amt6": "Bill Statement (Apr)",
    "pay_amt1": "Payment Made (Sep)",
    "pay_amt2": "Payment Made (Aug)",
    "pay_amt3": "Payment Made (Jul)",
    "pay_amt4": "Payment Made (Jun)",
    "pay_amt5": "Payment Made (May)",
    "pay_amt6": "Payment Made (Apr)",
    "avg_bill_amt": "6M Avg Bill Statement",
    "max_bill_amt": "6M Peak Bill Statement",
    "total_bill_amt": "6M Total Billed",
    "avg_pay_amt": "6M Avg Payment",
    "total_pay_amt": "6M Total Paid",
    "pay_to_bill_ratio": "Pay-to-Bill Ratio",
    "months_delayed": "Delayed Months (6M)",
    "max_delay": "Worst Delay Tier (6M)",
    "avg_delay": "Avg Delay Status (6M)",
    "credit_util_proxy": "Credit Utilization Proxy",
}

_TREE_EXPLAINER_CACHE: dict[int, Any] = {}


def format_feature_label(raw_name: str) -> str:
    """Convert transformed ColumnTransformer feature name to a clean display label."""
    clean = raw_name.split("__")[-1]
    if clean in FEATURE_LABELS:
        return FEATURE_LABELS[clean]
    # One-hot encoded categorical variables (e.g., sex_1, education_2, marriage_1)
    if clean.startswith("sex_"):
        code = clean.split("_")[-1]
        return f"Gender = {'Male' if code == '1' else 'Female' if code == '2' else code}"
    if clean.startswith("education_"):
        code = clean.split("_")[-1]
        mapping = {"1": "Graduate", "2": "University", "3": "High School", "4": "Others"}
        return f"Education = {mapping.get(code, f'Code {code}')}"
    if clean.startswith("marriage_"):
        code = clean.split("_")[-1]
        mapping = {"1": "Married", "2": "Single", "3": "Others"}
        return f"Marital = {mapping.get(code, f'Code {code}')}"
    return clean.replace("_", " ").title()


def _get_tree_explainer(classifier: Any) -> Any:
    """Return a cached SHAP TreeExplainer keyed by classifier object id."""
    import shap

    key = id(classifier)
    if key not in _TREE_EXPLAINER_CACHE:
        _TREE_EXPLAINER_CACHE[key] = shap.TreeExplainer(classifier)
    return _TREE_EXPLAINER_CACHE[key]


def _extract_feature_value(X_eng: pd.DataFrame, clean_name: str) -> Any:
    """Look up the applicant's original/engineered feature value for display."""
    if clean_name in X_eng.columns:
        val = X_eng[clean_name].iloc[0]
        return round(float(val), 4) if isinstance(val, (float, np.floating)) else val
    for prefix in ("sex_", "education_", "marriage_"):
        if clean_name.startswith(prefix):
            col = prefix[:-1]
            code = clean_name.split("_")[-1]
            if col in X_eng.columns:
                return 1 if str(int(X_eng[col].iloc[0])) == code else 0
    return None


def explain_applicant(
    applicant_df: pd.DataFrame,
    pipeline: Any = None,
    max_features: int = 12,
) -> dict[str, Any]:
    """Compute exact additive local explanations for a single applicant.

    Returns a dictionary containing:
    - method: explanation algorithm used
    - space: 'probability' or 'log_odds'
    - unit: 'pp' (percentage points) or 'log-odds'
    - base_value: model baseline output in `space`
    - output_value: reconstructed model output in `space` (`base + sum(all contributions)`)
    - predicted_prob: model default probability in [0, 1]
    - contributions: top `max_features` dicts sorted by |impact|
    - positive_factors: risk-increasing factors (impact > 0)
    - negative_factors: risk-decreasing factors (impact < 0)
    """
    if pipeline is None:
        pipeline = load_champion_model()
    if pipeline is None:
        return {
            "method": "Unavailable",
            "space": "probability",
            "unit": "pp",
            "base_value": 0.0,
            "output_value": 0.0,
            "predicted_prob": 0.0,
            "contributions": [],
            "positive_factors": [],
            "negative_factors": [],
        }

    X_raw = pd.DataFrame(
        [{col: float(applicant_df[col].iloc[0]) if col in applicant_df.columns else 0.0 for col in FEATURE_COLUMNS}]
    )

    engineer = pipeline.named_steps.get("engineer")
    preprocessor = pipeline.named_steps.get("preprocess")
    classifier = pipeline.named_steps.get("classifier")

    X_eng = engineer.transform(X_raw)
    X_trans = preprocessor.transform(X_eng)
    feature_names = [f.split("__")[-1] for f in preprocessor.get_feature_names_out()]
    pred_prob = float(pipeline.predict_proba(X_raw)[0, 1])

    all_contribs: list[dict[str, Any]] = []
    method = "Unknown"
    space = "probability"
    unit = "pp"
    base_value = 0.5
    output_value = pred_prob

    # Case 1: Tree / Ensemble models -> exact SHAP TreeExplainer
    if hasattr(classifier, "estimators_") or hasattr(classifier, "tree_"):
        try:
            explainer = _get_tree_explainer(classifier)
            shap_values = explainer.shap_values(X_trans)
            exp_val = explainer.expected_value
            cls_name = type(classifier).__name__

            # Determine exact output space from classifier type and shape
            if cls_name == "GradientBoostingClassifier":
                vals = np.asarray(shap_values, dtype=float)[0] if np.asarray(shap_values).ndim == 2 else np.asarray(shap_values, dtype=float).flatten()
                base_value = float(np.asarray(exp_val, dtype=float).flatten()[0])
                output_value = base_value + float(np.sum(vals))
                method = "SHAP TreeExplainer (Gradient Boosting Margin)"
                space = "log_odds"
                unit = "log-odds"
            else:
                # DecisionTreeClassifier / RandomForestClassifier in sklearn output probability space
                arr = np.asarray(shap_values, dtype=float)
                if isinstance(shap_values, list) and len(shap_values) == 2:
                    vals = np.asarray(shap_values[1], dtype=float)[0]
                    base_value = float(np.asarray(exp_val, dtype=float).flatten()[1])
                elif arr.ndim == 3 and arr.shape[2] == 2:
                    vals = arr[0, :, 1]
                    base_value = float(np.asarray(exp_val, dtype=float).flatten()[1])
                else:
                    vals = arr.flatten()
                    base_value = float(np.asarray(exp_val, dtype=float).flatten()[0])
                output_value = base_value + float(np.sum(vals))
                method = f"SHAP TreeExplainer ({cls_name})"
                space = "probability"
                unit = "pp"

            for raw_feat, sv in zip(feature_names, vals):
                impact_raw = float(sv)
                impact_display = impact_raw * 100.0 if space == "probability" else impact_raw
                all_contribs.append(
                    {
                        "feature": raw_feat,
                        "display_name": format_feature_label(raw_feat),
                        "value": _extract_feature_value(X_eng, raw_feat),
                        "impact": impact_raw,
                        "impact_display": impact_display,
                        "direction": (
                            "risk_increasing"
                            if impact_raw > 1e-4
                            else ("risk_decreasing" if impact_raw < -1e-4 else "neutral")
                        ),
                    }
                )
        except Exception as e:
            warnings.warn(f"SHAP TreeExplainer failed: {e}")

    # Case 2: Linear classifier (Logistic Regression) -> exact additive log-odds contribution
    elif hasattr(classifier, "coef_") and hasattr(classifier, "intercept_"):
        coefs = np.asarray(classifier.coef_, dtype=float).flatten()
        x_vec = np.asarray(X_trans, dtype=float).flatten()
        vals = coefs * x_vec
        base_value = float(np.asarray(classifier.intercept_, dtype=float).flatten()[0])
        output_value = base_value + float(np.sum(vals))
        method = "Exact Linear Attribution (Standardized Log-Odds)"
        space = "log_odds"
        unit = "log-odds"

        for raw_feat, sv in zip(feature_names, vals):
            impact_raw = float(sv)
            all_contribs.append(
                {
                    "feature": raw_feat,
                    "display_name": format_feature_label(raw_feat),
                    "value": _extract_feature_value(X_eng, raw_feat),
                    "impact": impact_raw,
                    "impact_display": impact_raw,
                    "direction": (
                        "risk_increasing"
                        if impact_raw > 1e-4
                        else ("risk_decreasing" if impact_raw < -1e-4 else "neutral")
                    ),
                }
            )

    all_contribs.sort(key=lambda x: abs(x["impact"]), reverse=True)
    positive_factors = [c for c in all_contribs if c["impact"] > 1e-4][:6]
    negative_factors = [c for c in all_contribs if c["impact"] < -1e-4][:6]

    return {
        "method": method,
        "space": space,
        "unit": unit,
        "base_value": base_value,
        "output_value": output_value,
        "predicted_prob": pred_prob,
        "contributions": all_contribs[:max_features],
        "positive_factors": positive_factors,
        "negative_factors": negative_factors,
    }


def get_feature_contributions(
    applicant_df: pd.DataFrame,
    pipeline: Any = None,
    max_features: int = 10,
) -> list[dict[str, Any]]:
    """Backward-compatible helper returning top sorted feature contribution dicts."""
    result = explain_applicant(applicant_df, pipeline=pipeline, max_features=max_features)
    return result["contributions"]


def compute_global_importance(
    pipeline: Any,
    X_sample: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """Compute real global feature importance on a held-out sample.

    - Tree models: mean |SHAP| value on `X_sample`
    - Logistic Regression: |standardized coefficient|
    """
    engineer = pipeline.named_steps.get("engineer")
    preprocessor = pipeline.named_steps.get("preprocess")
    classifier = pipeline.named_steps.get("classifier")

    X_eng = engineer.transform(X_sample[FEATURE_COLUMNS])
    X_trans = preprocessor.transform(X_eng)
    raw_names = [f.split("__")[-1] for f in preprocessor.get_feature_names_out()]
    display_names = [format_feature_label(n) for n in raw_names]

    if hasattr(classifier, "estimators_") or hasattr(classifier, "tree_"):
        explainer = _get_tree_explainer(classifier)
        sv = explainer.shap_values(X_trans)
        arr = np.asarray(sv, dtype=float)
        if isinstance(sv, list) and len(sv) == 2:
            vals = np.asarray(sv[1], dtype=float)
        elif arr.ndim == 3 and arr.shape[2] == 2:
            vals = arr[:, :, 1]
        else:
            vals = arr
        mean_abs = np.mean(np.abs(vals), axis=0)
        unit_label = (
            "Mean |SHAP| (log-odds)"
            if type(classifier).__name__ == "GradientBoostingClassifier"
            else "Mean |SHAP| (probability)"
        )
        df_imp = pd.DataFrame(
            {"feature": raw_names, "label": display_names, "importance": mean_abs}
        ).sort_values("importance", ascending=False)
        return df_imp.reset_index(drop=True), unit_label

    if hasattr(classifier, "coef_"):
        coefs = np.abs(np.asarray(classifier.coef_, dtype=float).flatten())
        df_imp = pd.DataFrame(
            {"feature": raw_names, "label": display_names, "importance": coefs}
        ).sort_values("importance", ascending=False)
        return df_imp.reset_index(drop=True), "|Standardized Coefficient| (log-odds)"

    return pd.DataFrame(columns=["feature", "label", "importance"]), "Unavailable"


def build_contribution_waterfall_chart(
    explanation_or_contribs: dict[str, Any] | list[dict[str, Any]],
    base_probability: float | None = None,
    height: int = 360,
) -> go.Figure:
    """Build a dark-graphite diverging horizontal contribution chart with exact units."""
    if isinstance(explanation_or_contribs, dict):
        items = list(reversed(explanation_or_contribs.get("contributions", [])))
        space = explanation_or_contribs.get("space", "log_odds")
        unit = explanation_or_contribs.get("unit", "log-odds")
        pred_pct = explanation_or_contribs.get("predicted_prob", 0.0) * 100.0
        method = explanation_or_contribs.get("method", "Attribution")
    else:
        items = list(reversed(explanation_or_contribs))
        space = "log_odds"
        unit = "log-odds"
        pred_pct = float(base_probability or 0.0)
        method = "Feature Attribution"

    if not items:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="No explanation data available", font=dict(color="#94A0B2")),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=220,
        )
        return fig

    names = [c.get("display_name") or format_feature_label(c["feature"]) for c in items]
    if "impact_display" in items[0]:
        vals = [float(c["impact_display"]) for c in items]
    else:
        vals = [float(c["impact"]) * (100.0 if space == "probability" else 1.0) for c in items]

    colors = ["#F43F5E" if v > 0 else "#10B981" for v in vals]
    text_labels = [f"{v:+.2f} pp" if space == "probability" else f"{v:+.3f}" for v in vals]
    axis_title = (
        "SHAP Contribution to Default Probability (percentage points)"
        if space == "probability"
        else f"Contribution to Default Log-Odds ({unit})"
    )

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#13161D", width=0.8)),
            text=text_labels,
            textposition="outside",
            textfont=dict(color="#E5E9F0", size=11, family="JetBrains Mono, monospace"),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Contribution: %{text}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Local Driver Attribution  ·  P(Default) = {pred_pct:.1f}%",
            font=dict(size=13, color="#E5E9F0", family="Plus Jakarta Sans, Inter, sans-serif"),
            x=0.01,
            y=0.97,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94A0B2", size=11, family="Plus Jakarta Sans, Inter, sans-serif"),
        margin=dict(l=12, r=56, t=48, b=36),
        height=height,
        xaxis=dict(
            title=axis_title,
            zeroline=True,
            zerolinecolor="rgba(184, 193, 206, 0.45)",
            zerolinewidth=1.2,
            gridcolor="rgba(148, 160, 178, 0.12)",
        ),
        yaxis=dict(gridcolor="rgba(148, 160, 178, 0.08)"),
        annotations=[
            dict(
                text=f"Method: {method}  ·  Red increases risk, Emerald reduces risk",
                xref="paper",
                yref="paper",
                x=0.0,
                y=-0.16,
                showarrow=False,
                font=dict(size=10, color="#6B778C"),
            )
        ],
    )
    return fig
