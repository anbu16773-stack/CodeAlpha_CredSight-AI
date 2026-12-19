"""Cached data, model, and leak-free evaluation split services for CredSight AI.

Keeps Streamlit caching concerns isolated from core ML modules so `src/data_loader.py`,
`src/train.py`, and `src/predict.py` remain framework-agnostic and unit-testable.
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split

from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN, load_or_fetch_dataset, load_saved_metadata
from src.train import BEST_MODEL_PATH, MODELS_DIR, load_model_metrics

TEST_SPLIT_RATIO = 0.20
SPLIT_RANDOM_STATE = 42


@st.cache_data(show_spinner=False)
def get_cached_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and cache the UCI Credit Card Clients dataset."""
    return load_or_fetch_dataset()


@st.cache_data(show_spinner=False)
def get_cached_metadata() -> dict[str, Any] | None:
    """Load cached dataset metadata."""
    return load_saved_metadata()


@st.cache_data(show_spinner=False)
def get_cached_metrics() -> dict[str, Any] | None:
    """Load serialized model evaluation metrics."""
    return load_model_metrics()


def clear_all_caches() -> None:
    """Clear Streamlit data and resource caches after retraining or refreshing data."""
    st.cache_data.clear()
    st.cache_resource.clear()


@st.cache_resource(show_spinner=False)
def get_cached_model(model_name: str | None = None) -> Any:
    """Load and cache a trained scikit-learn pipeline by name (or champion if None)."""
    if model_name:
        filename = f"{model_name.lower().replace(' ', '_')}.pkl"
        path = MODELS_DIR / filename
        if path.exists():
            return joblib.load(path)
    if BEST_MODEL_PATH.exists():
        return joblib.load(BEST_MODEL_PATH)
    return None


@st.cache_data(show_spinner=False)
def get_held_out_test_split() -> tuple[pd.DataFrame, pd.Series]:
    """Return the exact stratified 20% held-out test split matching `src/train.py`.

    Used by Fairness Audit, Policy Threshold Simulator, Calibration Curves, and XAI
    so evaluation never leaks training observations.
    """
    df, _ = load_or_fetch_dataset()
    df_clean = df.dropna(subset=[TARGET_COLUMN]).copy()
    X = df_clean[FEATURE_COLUMNS]
    y = df_clean[TARGET_COLUMN].astype(int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT_RATIO, stratify=y, random_state=SPLIT_RANDOM_STATE
    )
    return X_test, y_test


@st.cache_data(show_spinner=False)
def get_test_predictions_for_model(model_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true, y_prob) on the held-out stratified test split for a saved model."""
    X_test, y_test = get_held_out_test_split()
    pipe = get_cached_model(model_name)
    if pipe is None:
        raise FileNotFoundError(f"Saved model artifact not found for '{model_name}'.")
    probs = pipe.predict_proba(X_test)[:, 1]
    return y_test.to_numpy(dtype=int), np.asarray(probs, dtype=float)


@st.cache_data(show_spinner=False)
def get_calibration_curves_data(model_names: tuple[str, ...], n_bins: int = 10) -> dict[str, dict[str, list[float]]]:
    """Compute held-out probability calibration (reliability) curves for saved models."""
    cal_data: dict[str, dict[str, list[float]]] = {}
    for name in model_names:
        try:
            y_true, y_prob = get_test_predictions_for_model(name)
            frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
            cal_data[name] = {
                "mean_predicted": [round(float(x), 4) for x in mean_pred],
                "fraction_positive": [round(float(y), 4) for y in frac_pos],
            }
        except Exception:
            continue
    return cal_data


def get_champion_row(artifacts: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return the exact comparison_table row for the champion model."""
    if not artifacts or not artifacts.get("comparison_table"):
        return None
    champ_name = artifacts.get("champion_model")
    for row in artifacts["comparison_table"]:
        if row.get("Model") == champ_name:
            return row
    return max(artifacts["comparison_table"], key=lambda r: (r.get("ROC-AUC", 0.0), r.get("F1-Score", 0.0)))


def get_available_model_names(artifacts: dict[str, Any] | None = None) -> list[str]:
    """Return list of saved model names that actually exist on disk."""
    candidates: list[str] = []
    if artifacts and artifacts.get("comparison_table"):
        candidates = [r["Model"] for r in artifacts["comparison_table"]]
    else:
        candidates = ["Gradient Boosting", "Random Forest", "Decision Tree", "Logistic Regression"]

    available = []
    for name in candidates:
        path = MODELS_DIR / f"{name.lower().replace(' ', '_')}.pkl"
        if path.exists():
            available.append(name)
    return available
