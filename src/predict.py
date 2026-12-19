"""Inference, batch scoring, and probability-to-score service for CredSight AI.

Translates real UCI credit card default probabilities into:
- Credit Risk Category: Low Risk / Moderate Risk / High Risk
- Creditworthiness Probability: 1 - P(default)
- FICO-style Credit Score proxy (300-850) — clearly labeled as a linear mapping of P(default)
- Derived 6-month financial indicators from actual UCI features
- Mathematically exact local explanations (SHAP / linear log-odds)
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_loader import FEATURE_COLUMNS
from src.explainability import explain_applicant
from src.feature_engineering import engineer_credit_card_features
from src.prediction_history import log_prediction
from src.train import BEST_MODEL_PATH, MODELS_DIR, load_champion_model, load_model_metrics


def is_model_trained() -> bool:
    """Check if the champion model pipeline is saved and ready."""
    return BEST_MODEL_PATH.exists()


def load_model_by_name(model_name: str | None = None) -> tuple[Any, str]:
    """Load a specific saved pipeline by display name, or fall back to champion."""
    metrics = load_model_metrics() or {}
    champion_name = metrics.get("champion_model", "Champion Model")

    if model_name:
        filename = f"{model_name.lower().replace(' ', '_')}.pkl"
        path = MODELS_DIR / filename
        if path.exists():
            return joblib.load(path), model_name

    pipe = load_champion_model()
    return pipe, champion_name


def probability_to_credit_score(prob: float) -> int:
    """Linearly map predicted default probability (0.0 to 1.0) into a 300 to 850 score proxy."""
    p = float(np.clip(prob, 0.0, 1.0))
    return int(round(850.0 - p * 550.0))


def probability_to_risk_tier(prob: float, threshold: float = 0.50) -> tuple[str, str]:
    """Return Risk Category and CSS badge class based on probability and decision threshold."""
    p = float(np.clip(prob, 0.0, 1.0))
    if p < (threshold * 0.65):
        return "Low Risk", "low"
    elif p < threshold:
        return "Moderate Risk", "medium"
    else:
        return "High Risk", "high"


def predict_single_applicant(
    applicant_data: dict[str, Any],
    threshold: float = 0.50,
    model_name: str | None = None,
    log_to_history: bool = True,
    pipeline: Any = None,
) -> dict[str, Any]:
    """Run real model inference on a single applicant record with exact explanations.

    Input features must match the 23 explanatory variables of the UCI ID 350 dataset.
    """
    if not is_model_trained():
        raise RuntimeError("No trained model found. Please train models first in ML Intelligence.")

    if pipeline is not None:
        pipe = pipeline
        resolved_name = model_name or (load_model_metrics() or {}).get("champion_model", "Champion Model")
    else:
        pipe, resolved_name = load_model_by_name(model_name)

    input_df = pd.DataFrame([{col: float(applicant_data.get(col, 0.0)) for col in FEATURE_COLUMNS}])
    eng_df = engineer_credit_card_features(input_df)

    prob = float(pipe.predict_proba(input_df)[0, 1])
    score = probability_to_credit_score(prob)
    tier, badge_class = probability_to_risk_tier(prob, threshold=threshold)
    is_default = bool(prob >= threshold)

    # Exact local explanation
    explanation = explain_applicant(input_df, pipeline=pipe, max_features=12)

    # Optional audit log write (disabled for live sliders / exploration to prevent spam)
    customer_id = str(applicant_data.get("customer_id", "CUS-APPLICANT"))
    log_id = None
    if log_to_history:
        log_id = log_prediction(
            customer_id=customer_id,
            model_name=resolved_name,
            probability=round(prob * 100.0, 2),
            credit_score=score,
            risk_tier=tier,
            threshold=threshold,
        )

    # Derive real factual financial metrics from the applicant's inputs
    pay_1 = int(applicant_data.get("pay_1", 0))
    months_delayed = int(eng_df["months_delayed"].iloc[0])
    max_delay = int(eng_df["max_delay"].iloc[0])
    limit_bal = float(applicant_data.get("limit_bal", 1.0))
    bill_1 = float(applicant_data.get("bill_amt1", 0.0))
    util = round((bill_1 / max(limit_bal, 1.0)) * 100.0, 1)
    pay_to_bill_pct = round(float(eng_df["pay_to_bill_ratio"].iloc[0]) * 100.0, 1)
    avg_bill = float(eng_df["avg_bill_amt"].iloc[0])
    avg_pay = float(eng_df["avg_pay_amt"].iloc[0])
    total_bill = float(eng_df["total_bill_amt"].iloc[0])
    total_pay = float(eng_df["total_pay_amt"].iloc[0])

    # Factual risk summary derived strictly from the entered parameters
    insights: list[str] = []
    if pay_1 >= 2:
        insights.append(f"September statement is {pay_1} months past due — severe recent delinquency signal.")
    elif pay_1 == 1:
        insights.append("September statement shows a 1-month payment delay, elevating default risk.")
    elif pay_1 == -1:
        insights.append("September balance was paid in full — positive repayment signal.")
    elif pay_1 == -2:
        insights.append("No active card consumption recorded in the latest billing cycle.")
    else:
        insights.append("Account is current with revolving balance in September.")

    if months_delayed > 0:
        insights.append(
            f"Delinquency recorded in {months_delayed} of the past 6 months (worst delay: {max_delay} mo)."
        )
    else:
        insights.append("Zero payment delays across all 6 observed billing cycles.")

    if util > 80.0:
        insights.append(f"Credit utilization is elevated at {util:.1f}% of the NT$ {limit_bal:,.0f} limit.")
    elif util >= 30.0:
        insights.append(f"Credit utilization is moderate at {util:.1f}% of the NT$ {limit_bal:,.0f} limit.")
    else:
        insights.append(f"Credit utilization is conservative at {util:.1f}% of the NT$ {limit_bal:,.0f} limit.")

    if total_bill > 0:
        insights.append(f"6-month cumulative repayment covers {pay_to_bill_pct:.1f}% of billed statements.")

    return {
        "prediction_id": log_id,
        "model_used": resolved_name,
        "default_probability": round(prob * 100.0, 2),
        "creditworthiness_probability": round((1.0 - prob) * 100.0, 2),
        "predicted_label": 1 if is_default else 0,
        "risk_tier": tier,
        "badge_class": badge_class,
        "credit_score": score,
        "threshold_used": threshold,
        "insights": insights,
        "utilization_pct": util,
        "engineered_metrics": {
            "credit_util_pct": util,
            "pay_to_bill_pct": pay_to_bill_pct,
            "months_delayed": months_delayed,
            "max_delay": max_delay,
            "avg_bill_amt": round(avg_bill, 0),
            "avg_pay_amt": round(avg_pay, 0),
            "total_bill_amt": round(total_bill, 0),
            "total_pay_amt": round(total_pay, 0),
        },
        "contributions": explanation["contributions"],
        "explanation": explanation,
    }


def predict_batch_dataframe(
    df: pd.DataFrame,
    threshold: float = 0.50,
    model_name: str | None = None,
    pipeline: Any = None,
) -> pd.DataFrame:
    """Score an entire DataFrame of applicants using the selected (or champion) pipeline."""
    if not is_model_trained():
        raise RuntimeError("Model is not trained yet.")

    if pipeline is not None:
        pipe = pipeline
    else:
        pipe, _ = load_model_by_name(model_name)

    # Align features in exact expected order and impute non-numeric/missing safely
    aligned = pd.DataFrame(index=df.index)
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            aligned[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            aligned[col] = np.nan

    probs = pipe.predict_proba(aligned)[:, 1]
    result = df.copy()
    result["default_probability_pct"] = np.round(probs * 100.0, 2)
    result["creditworthiness_pct"] = np.round((1.0 - probs) * 100.0, 2)
    result["predicted_credit_score"] = [probability_to_credit_score(p) for p in probs]
    result["risk_classification"] = [probability_to_risk_tier(p, threshold)[0] for p in probs]
    result["predicted_default"] = (probs >= threshold).astype(int)
    return result
