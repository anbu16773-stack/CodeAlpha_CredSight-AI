"""Plotly visualization library for CredSight AI.

Strict dark graphite + emerald + soft silver fintech palette:
- Canvas: transparent (inherits #13161D card surface)
- Primary text: #E5E9F0 | Secondary: #94A0B2 | Muted: #6B778C
- Gridlines: rgba(148, 160, 178, 0.10)
- Emerald (Low risk / Positive / Champion): #10B981
- Amber (Moderate risk): #F59E0B
- Rose (High risk / Default): #F43F5E
- Silver tones (comparison series): #C0C8D4, #7D899C
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

RISK_COLORS: dict[str, str] = {
    "Low Risk": "#10B981",
    "Moderate Risk": "#F59E0B",
    "Medium Risk": "#F59E0B",
    "High Risk": "#F43F5E",
    "Non-Default": "#10B981",
    "Default": "#F43F5E",
}

MODEL_COLORS: dict[str, str] = {
    "Gradient Boosting": "#10B981",
    "Random Forest": "#34D399",
    "Decision Tree": "#C0C8D4",
    "Logistic Regression": "#6B778C",
}

RISK_ORDER: list[str] = ["Low Risk", "Moderate Risk", "High Risk"]

FONT_FAMILY = "Plus Jakarta Sans, Inter, sans-serif"
MONO_FAMILY = "JetBrains Mono, ui-monospace, monospace"
GRID_COLOR = "rgba(148, 160, 178, 0.10)"


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 350) -> go.Figure:
    """Apply consistent minimal dark-graphite Plotly styling."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=13, color="#E5E9F0", family=FONT_FAMILY),
            x=0.01,
            y=0.96,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94A0B2", size=11, family=FONT_FAMILY),
        margin=dict(l=14, r=14, t=46, b=20),
        height=height,
        hoverlabel=dict(
            bgcolor="#1A1E27",
            font_size=12,
            font_family=FONT_FAMILY,
            font_color="#E5E9F0",
            bordercolor="#32394A",
        ),
    )
    return fig


def build_risk_gauge_chart(
    score: int, risk_category: str, is_live: bool = True
) -> go.Figure:
    """Render a sleek semi-circular credit score proxy dial (300–850)."""
    bar_color = RISK_COLORS.get(risk_category, "#10B981")
    label = "Credit Score Proxy (300–850)" if is_live else "Credit Score (300–850)"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"font": {"size": 44, "color": "#E5E9F0", "family": MONO_FAMILY}},
            title={"text": label, "font": {"size": 12, "color": "#94A0B2", "family": FONT_FAMILY}},
            gauge={
                "axis": {
                    "range": [300, 850],
                    "tickwidth": 1,
                    "tickcolor": "#6B778C",
                    "tickfont": {"size": 10, "color": "#6B778C", "family": MONO_FAMILY},
                },
                "bar": {"color": bar_color, "thickness": 0.24},
                "bgcolor": "#1A1E27",
                "borderwidth": 1,
                "bordercolor": "#232834",
                "steps": [
                    {"range": [300, 575], "color": "rgba(244, 63, 94, 0.14)"},
                    {"range": [575, 685], "color": "rgba(245, 158, 11, 0.12)"},
                    {"range": [685, 850], "color": "rgba(16, 185, 129, 0.14)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=42, b=10),
        height=245,
    )
    return fig


def build_risk_distribution_chart(df: pd.DataFrame, is_live: bool = True) -> go.Figure:
    """Donut chart for risk category proportions."""
    counts = df["Risk Category"].value_counts().reset_index()
    counts.columns = ["Risk Category", "Accounts"]
    fig = px.pie(
        counts,
        names="Risk Category",
        values="Accounts",
        hole=0.68,
        color="Risk Category",
        color_discrete_map=RISK_COLORS,
    )
    fig.update_traces(
        textposition="outside",
        textinfo="percent+label",
        textfont=dict(size=11, color="#C0C8D4"),
        marker=dict(line=dict(color="#13161D", width=2)),
        hovertemplate="<b>%{label}</b><br>%{value:,} accounts (%{percent})<extra></extra>",
    )
    fig.update_layout(showlegend=False)
    return _apply_clean_layout(fig, "Portfolio Risk Distribution", height=320)


def build_confusion_matrix_chart(
    matrix: list[list[int]], model_name: str, is_live: bool = True
) -> go.Figure:
    """Annotated 2x2 confusion matrix heatmap in deep graphite & emerald."""
    labels = ["Non-Default (0)", "Default (1)"]
    total = max(sum(sum(row) for row in matrix), 1)
    text_labels = [
        [
            f"<b>TN</b><br>{matrix[0][0]:,}<br>({matrix[0][0]/total*100:.1f}%)",
            f"<b>FP</b><br>{matrix[0][1]:,}<br>({matrix[0][1]/total*100:.1f}%)",
        ],
        [
            f"<b>FN</b><br>{matrix[1][0]:,}<br>({matrix[1][0]/total*100:.1f}%)",
            f"<b>TP</b><br>{matrix[1][1]:,}<br>({matrix[1][1]/total*100:.1f}%)",
        ],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            text=text_labels,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#E5E9F0", "family": MONO_FAMILY},
            colorscale=[[0, "#1A1E27"], [0.5, "#153D32"], [1, "#10B981"]],
            showscale=False,
            xgap=4,
            ygap=4,
        )
    )
    fig.update_xaxes(title="Predicted Class", side="bottom")
    fig.update_yaxes(title="Actual Class", autorange="reversed")
    prefix = "Held-Out Confusion Matrix" if is_live else "Confusion Matrix"
    return _apply_clean_layout(fig, f"{prefix} · {model_name}", height=345)


def build_model_comparison_chart(
    metrics_df: pd.DataFrame, is_live: bool = True, height: int = 370
) -> go.Figure:
    """Grouped bar chart comparing all classifiers across real evaluation metrics."""
    metric_cols = [
        c for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
        if c in metrics_df.columns
    ]
    melted = metrics_df.melt(
        id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score"
    )
    fig = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        text_auto=".3f",
    )
    fig.update_traces(
        marker=dict(line=dict(color="#13161D", width=0.8)),
        textfont=dict(size=9.5, family=MONO_FAMILY, color="#C0C8D4"),
        textposition="outside",
    )
    fig.update_yaxes(range=[0, 1.08], title="Score", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_xaxes(title="", gridcolor=GRID_COLOR)
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=1.12,
            x=0,
            font=dict(color="#C0C8D4", size=11),
            title=dict(text=""),
        )
    )
    return _apply_clean_layout(fig, "Multi-Model Evaluation Benchmark", height=height)


def build_roc_curve_chart(
    roc_data: dict[str, tuple[list[float], list[float], float]],
    is_live: bool = True,
    height: int = 355,
) -> go.Figure:
    """ROC-AUC curve overlay across all trained classifiers."""
    fig = go.Figure()
    for model_name, (fpr, tpr, auc_val) in roc_data.items():
        width = 2.6 if model_name == "Gradient Boosting" else 1.9
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{model_name} ({auc_val:.3f})",
                line=dict(width=width, color=MODEL_COLORS.get(model_name, "#10B981")),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random (0.500)",
            line=dict(dash="dash", color="#4B5568", width=1.2),
        )
    )
    fig.update_xaxes(title="False Positive Rate", range=[0, 1], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(title="True Positive Rate", range=[0, 1.02], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=-0.27,
            x=0,
            font=dict(color="#C0C8D4", size=10.5),
            title=dict(text=""),
        )
    )
    return _apply_clean_layout(fig, "ROC Curves (Held-Out Test Set)", height=height)


def build_pr_curve_chart(pr_data: dict[str, dict[str, Any]], height: int = 355) -> go.Figure:
    """Precision-Recall curve overlay across all trained classifiers."""
    fig = go.Figure()
    for model_name, vals in pr_data.items():
        width = 2.6 if model_name == "Gradient Boosting" else 1.9
        fig.add_trace(
            go.Scatter(
                x=vals["recall"],
                y=vals["precision"],
                mode="lines",
                name=f"{model_name} (AP={vals['ap']:.3f})",
                line=dict(width=width, color=MODEL_COLORS.get(model_name, "#10B981")),
            )
        )
    fig.update_xaxes(title="Recall", range=[0, 1], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(title="Precision", range=[0, 1.02], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=-0.27,
            x=0,
            font=dict(color="#C0C8D4", size=10.5),
            title=dict(text=""),
        )
    )
    return _apply_clean_layout(fig, "Precision-Recall Curves (Class Imbalance View)", height=height)


def build_calibration_chart(
    cal_data: dict[str, dict[str, list[float]]], height: int = 355
) -> go.Figure:
    """Probability calibration (reliability) curve on held-out predictions."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(dash="dash", color="#4B5568", width=1.2),
        )
    )
    for model_name, vals in cal_data.items():
        fig.add_trace(
            go.Scatter(
                x=vals["mean_predicted"],
                y=vals["fraction_positive"],
                mode="lines+markers",
                name=model_name,
                marker=dict(size=6),
                line=dict(width=2, color=MODEL_COLORS.get(model_name, "#10B981")),
            )
        )
    fig.update_xaxes(title="Mean Predicted Probability", range=[0, 1], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(title="Observed Default Fraction", range=[0, 1.02], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=-0.27,
            x=0,
            font=dict(color="#C0C8D4", size=10.5),
            title=dict(text=""),
        )
    )
    return _apply_clean_layout(fig, "Reliability Diagram (Probability Calibration)", height=height)


def build_feature_importance_chart(
    importance_rows: list[dict[str, Any]], model_name: str, height: int = 355
) -> go.Figure:
    """Horizontal bar chart of saved permutation feature importances."""
    if not importance_rows:
        return _apply_clean_layout(go.Figure(), f"Feature Importance · {model_name}", height=height)
    imp_df = pd.DataFrame(importance_rows).head(12).sort_values("importance_mean", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=imp_df["importance_mean"],
            y=imp_df["feature"],
            error_x=dict(type="data", array=imp_df["importance_std"], visible=True, color="#6B778C", thickness=1.2),
            orientation="h",
            marker=dict(color="#10B981", line=dict(color="#13161D", width=0.6)),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>AUC Drop: %{x:.5f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Mean ROC-AUC Drop on Permutation", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(title="", gridcolor=GRID_COLOR)
    return _apply_clean_layout(fig, f"Top Permutation Importances · {model_name}", height=height)


def build_correlation_heatmap(
    df: pd.DataFrame, columns: list[str], title: str = "Feature Correlation Matrix (Pearson)", height: int = 520
) -> go.Figure:
    """Interactive dark-graphite Pearson correlation heatmap."""
    corr = df[columns].corr().round(2)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            colorscale=[[0.0, "#F43F5E"], [0.5, "#1A1E27"], [1.0, "#10B981"]],
            zmin=-1,
            zmax=1,
            colorbar=dict(
                title=dict(text="r", font=dict(color="#94A0B2")),
                tickfont=dict(color="#94A0B2", family=MONO_FAMILY, size=10),
                thickness=12,
            ),
            hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Pearson r = %{z:.2f}<extra></extra>",
        )
    )
    fig.update_xaxes(tickangle=-40, tickfont=dict(size=10))
    fig.update_yaxes(tickfont=dict(size=10), autorange="reversed")
    fig = _apply_clean_layout(fig, title, height=height)
    fig.update_layout(margin=dict(l=14, r=14, t=48, b=68))
    return fig


def build_global_shap_bar_chart(
    imp_df: pd.DataFrame, unit_label: str, model_name: str, top_n: int = 15, height: int = 410
) -> go.Figure:
    """Horizontal bar chart of real global SHAP / standardized coefficient magnitudes."""
    top_df = imp_df.head(top_n).sort_values("importance", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top_df["importance"],
            y=top_df["label"],
            orientation="h",
            marker=dict(color="#10B981", line=dict(color="#13161D", width=0.6)),
            text=[f"{v:.4f}" for v in top_df["importance"]],
            textposition="outside",
            textfont=dict(size=10, color="#C0C8D4", family=MONO_FAMILY),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Magnitude: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title=unit_label, gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(title="", gridcolor=GRID_COLOR)
    fig = _apply_clean_layout(fig, f"Global Model Attribution · {model_name}", height=height)
    fig.update_layout(margin=dict(l=14, r=54, t=46, b=28))
    return fig
