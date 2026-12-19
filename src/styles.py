"""CredSight AI v3 Design System — Institutional Dark Graphite & Emerald Fintech UI.

Palette:
- App Canvas (Obsidian Graphite): #0B0D11
- Sidebar Surface:                #0F1218
- Elevated Card Surface:          #13161D
- Recessed Input / Sub-Surface:   #1A1E27
- Hairline Border:                #232834
- Hover Border:                   #32394A
- Primary Accent (Emerald):       #10B981
- Primary Accent Hover:           #059669
- Primary Accent Soft:            #34D399
- Secondary Accent (Silver):      #C0C8D4
- Primary Text:                   #E5E9F0
- Secondary Text:                 #94A0B2
- Muted Text:                     #6B778C
- Semantic Amber (Moderate Risk): #F59E0B
- Semantic Rose (High Risk):      #F43F5E
"""

from __future__ import annotations

import html

import streamlit as st

from src.icons import get_icon_svg


def inject_custom_css() -> None:
    """Inject the completely redesigned minimal fintech CSS theme."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --bg-canvas: #0B0D11;
            --bg-sidebar: #0F1218;
            --bg-surface: #13161D;
            --bg-elevated: #1A1E27;
            --border-subtle: #232834;
            --border-strong: #32394A;
            --accent-emerald: #10B981;
            --accent-emerald-dim: rgba(16, 185, 129, 0.10);
            --accent-emerald-border: rgba(16, 185, 129, 0.30);
            --accent-silver: #C0C8D4;
            --text-primary: #E5E9F0;
            --text-secondary: #94A0B2;
            --text-muted: #6B778C;
            --risk-low: #10B981;
            --risk-mod: #F59E0B;
            --risk-high: #F43F5E;
        }

        /* Global resets & typography */
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--text-primary);
            -webkit-font-smoothing: antialiased;
        }

        .stApp {
            background-color: var(--bg-canvas);
        }

        /* Hide default Streamlit chrome while keeping sidebar toggle usable */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: transparent;
            border-bottom: none;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 3.5rem;
            padding-left: 2.2rem;
            padding-right: 2.2rem;
            max-width: 1440px;
        }

        /* Monospace helper for financial & ML figures */
        .cs-mono {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-variant-numeric: tabular-nums;
        }

        /* ===== SIDEBAR ===== */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-subtle) !important;
        }

        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1.1rem;
        }

        .cs-brand {
            display: flex;
            align-items: center;
            gap: 0.72rem;
            padding: 0.15rem 0 1.05rem 0;
            margin-bottom: 0.85rem;
            border-bottom: 1px solid var(--border-subtle);
        }

        .cs-brand-mark {
            display: flex;
            align-items: center;
            justify-content: center;
            width: 34px;
            height: 34px;
            border-radius: 8px;
            background: var(--accent-emerald-dim);
            border: 1px solid var(--accent-emerald-border);
            color: var(--accent-emerald);
            flex-shrink: 0;
        }

        .cs-brand-name {
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.02em;
            line-height: 1.15;
        }

        .cs-brand-tag {
            font-size: 0.68rem;
            font-weight: 500;
            color: var(--text-muted);
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-top: 0.12rem;
        }

        .cs-nav-group-label {
            font-size: 0.66rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin: 0.85rem 0 0.4rem 0.25rem;
        }

        /* Sidebar nav buttons */
        section[data-testid="stSidebar"] .stButton > button {
            background: transparent !important;
            border: 1px solid transparent !important;
            color: var(--text-secondary) !important;
            border-radius: 8px !important;
            padding: 0.48rem 0.75rem !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            justify-content: flex-start !important;
            text-align: left !important;
            margin-bottom: 0.08rem !important;
            box-shadow: none !important;
            transition: all 0.15s ease !important;
        }

        section[data-testid="stSidebar"] .stButton > button:hover {
            background: var(--bg-elevated) !important;
            color: var(--text-primary) !important;
            border-color: var(--border-subtle) !important;
        }

        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: var(--accent-emerald-dim) !important;
            border: 1px solid var(--accent-emerald-border) !important;
            color: #34D399 !important;
            font-weight: 600 !important;
        }

        section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
            background: rgba(16, 185, 129, 0.15) !important;
            border-color: rgba(16, 185, 129, 0.45) !important;
        }

        .cs-sidebar-status {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 0.85rem 0.95rem;
            margin-top: 1.15rem;
            font-size: 0.76rem;
            color: var(--text-secondary);
            line-height: 1.55;
        }

        .cs-sidebar-dot {
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--accent-emerald);
            margin-right: 0.4rem;
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18);
        }

        /* ===== CONTAINERS & CARDS ===== */
        div[data-testid="stVerticalBlockBorderWrapper"] > div,
        div[data-testid="stForm"] {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            padding: 1.15rem 1.25rem !important;
        }

        /* Keep nested bordered cards subtle */
        div[data-testid="stForm"] {
            padding: 1.25rem 1.35rem !important;
        }

        /* ===== INPUTS & CONTROLS ===== */
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stSelectbox > div > div,
        .stMultiSelect > div > div {
            background-color: var(--bg-elevated) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 8px !important;
            color: var(--text-primary) !important;
            font-size: 0.86rem !important;
        }

        .stTextInput > div > div > input:focus,
        .stNumberInput > div > div > input:focus {
            border-color: var(--accent-emerald) !important;
            box-shadow: 0 0 0 1px var(--accent-emerald) !important;
        }

        label[data-testid="stWidgetLabel"] p {
            font-size: 0.78rem !important;
            font-weight: 500 !important;
            color: var(--text-secondary) !important;
        }

        /* ===== BUTTONS ===== */
        .stButton > button,
        .stDownloadButton > button,
        .stFormSubmitButton > button {
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
            letter-spacing: 0.005em !important;
            transition: all 0.16s ease !important;
            padding: 0.5rem 1rem !important;
        }

        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {
            background-color: var(--accent-emerald) !important;
            color: #062419 !important;
            border: 1px solid #059669 !important;
            box-shadow: none !important;
        }

        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {
            background-color: #34D399 !important;
            border-color: #10B981 !important;
        }

        .stButton > button[kind="secondary"],
        .stDownloadButton > button[kind="secondary"] {
            background-color: var(--bg-elevated) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-strong) !important;
        }

        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button[kind="secondary"]:hover {
            border-color: var(--accent-emerald-border) !important;
            color: #FFFFFF !important;
        }

        /* ===== TABS ===== */
        .stTabs [data-baseweb="tab-list"] {
            background-color: transparent;
            gap: 0.25rem;
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 0;
            margin-bottom: 0.85rem;
        }

        .stTabs [data-baseweb="tab"] {
            background-color: transparent !important;
            color: var(--text-secondary) !important;
            padding: 0.55rem 1.05rem !important;
            font-size: 0.83rem !important;
            font-weight: 600 !important;
            border: none !important;
            border-bottom: 2px solid transparent !important;
            border-radius: 0 !important;
        }

        .stTabs [data-baseweb="tab"]:hover {
            color: var(--text-primary) !important;
        }

        .stTabs [aria-selected="true"] {
            color: #34D399 !important;
            border-bottom: 2px solid var(--accent-emerald) !important;
            background: transparent !important;
        }

        /* ===== METRICS & DATAFRAMES ===== */
        div[data-testid="stMetric"] {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }

        div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
            font-size: 0.72rem !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-muted) !important;
        }

        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', ui-monospace, monospace !important;
            font-size: 1.35rem !important;
            color: var(--text-primary) !important;
            font-variant-numeric: tabular-nums;
        }

        div[data-testid="stDataFrame"] {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            overflow: hidden;
        }

        /* ===== PAGE HEADER ===== */
        .cs-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 0 0 1.05rem 0;
            margin-bottom: 1.25rem;
            border-bottom: 1px solid var(--border-subtle);
        }

        .cs-header-left {
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }

        .cs-header-icon {
            display: flex;
            align-items: center;
            justify-content: center;
            width: 38px;
            height: 38px;
            border-radius: 9px;
            background: var(--accent-emerald-dim);
            border: 1px solid var(--accent-emerald-border);
            color: var(--accent-emerald);
        }

        .cs-header h1 {
            margin: 0;
            font-size: 1.38rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--text-primary);
            line-height: 1.2;
        }

        .cs-header p {
            margin: 0.18rem 0 0 0;
            font-size: 0.82rem;
            color: var(--text-secondary);
        }

        .cs-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.78rem;
            border-radius: 9999px;
            font-size: 0.73rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            border: 1px solid var(--border-strong);
            color: var(--accent-silver);
            background: var(--bg-surface);
        }

        .cs-pill.live {
            background: var(--accent-emerald-dim);
            border-color: var(--accent-emerald-border);
            color: #34D399;
        }

        .cs-pill.warn {
            background: rgba(245, 158, 11, 0.10);
            border-color: rgba(245, 158, 11, 0.30);
            color: #FBBF24;
        }

        /* ===== KPI CARDS ===== */
        .cs-kpi {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-height: 112px;
            transition: border-color 0.16s ease;
        }

        .cs-kpi:hover {
            border-color: var(--border-strong);
        }

        .cs-kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.55rem;
        }

        .cs-kpi-label {
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-muted);
        }

        .cs-kpi-icon {
            display: flex;
            align-items: center;
            justify-content: center;
            width: 28px;
            height: 28px;
            border-radius: 7px;
            background: var(--bg-elevated);
            border: 1px solid var(--border-subtle);
        }

        .cs-kpi-value {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.55rem;
            font-weight: 600;
            letter-spacing: -0.025em;
            color: var(--text-primary);
            line-height: 1.15;
        }

        .cs-kpi-sub {
            font-size: 0.75rem;
            color: var(--text-secondary);
            margin-top: 0.4rem;
        }

        /* ===== SECTION HEADINGS ===== */
        .cs-section-kicker {
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: var(--accent-emerald);
            margin-bottom: 0.2rem;
        }

        .cs-section-title {
            font-size: 1.25rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            margin: 0 0 0.25rem 0;
        }

        .cs-section-desc {
            font-size: 0.84rem;
            color: var(--text-secondary);
            margin: 0 0 1rem 0;
        }

        /* ===== BANNERS ===== */
        .cs-banner {
            display: flex;
            align-items: flex-start;
            gap: 0.7rem;
            border-radius: 10px;
            padding: 0.78rem 1.05rem;
            font-size: 0.82rem;
            line-height: 1.48;
            margin-bottom: 1.1rem;
            border: 1px solid var(--border-subtle);
            background: var(--bg-surface);
            color: var(--text-secondary);
        }

        .cs-banner.info {
            border-left: 3px solid var(--accent-emerald);
        }

        .cs-banner.warning {
            border-left: 3px solid var(--risk-mod);
            background: rgba(245, 158, 11, 0.05);
            color: #E5E9F0;
        }

        /* ===== RISK PILLS ===== */
        .risk-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            padding: 0.28rem 0.78rem;
            border-radius: 9999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }

        .risk-pill.low {
            background: rgba(16, 185, 129, 0.12);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }

        .risk-pill.medium {
            background: rgba(245, 158, 11, 0.12);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }

        .risk-pill.high {
            background: rgba(244, 63, 94, 0.12);
            color: #FB7185;
            border: 1px solid rgba(244, 63, 94, 0.35);
        }

        /* ===== LANDING PAGE ===== */
        .cs-hero {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 2.5rem 2.4rem;
            margin-bottom: 1.5rem;
        }

        .cs-hero-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: var(--accent-emerald-dim);
            border: 1px solid var(--accent-emerald-border);
            color: #34D399;
            border-radius: 9999px;
            padding: 0.28rem 0.8rem;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            margin-bottom: 1.1rem;
        }

        .cs-hero-title {
            font-size: 2.55rem;
            font-weight: 800;
            letter-spacing: -0.035em;
            line-height: 1.1;
            color: var(--text-primary);
            margin: 0 0 0.9rem 0;
        }

        .cs-hero-title span {
            color: var(--accent-emerald);
        }

        .cs-hero-subtitle {
            font-size: 1rem;
            line-height: 1.62;
            color: var(--text-secondary);
            max-width: 580px;
            margin: 0;
        }

        .cs-feature-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 1.25rem;
            height: 100%;
        }

        .cs-step-num {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--accent-emerald);
            letter-spacing: 0.06em;
            margin-bottom: 0.45rem;
        }

        .cs-stat-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.52rem 0;
            border-bottom: 1px solid var(--border-subtle);
            font-size: 0.82rem;
        }

        .cs-stat-row:last-child {
            border-bottom: none;
        }

        .cs-stat-key {
            color: var(--text-secondary);
        }

        .cs-stat-val {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            color: var(--text-primary);
        }

        .lucide-icon {
            vertical-align: middle;
            display: inline-block;
            flex-shrink: 0;
        }

        /* Expander polish */
        div[data-testid="stExpander"] {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
        }

        /* Subtle divider */
        hr {
            border-color: var(--border-subtle) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    icon_name: str = "LayoutDashboard",
    is_live: bool = False,
    badge_text: str | None = None,
) -> None:
    """Render minimal institutional header bar."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    icon_svg = get_icon_svg(icon_name, size=19, color="#10B981")

    pill_cls = "live" if is_live else "warn"
    pill_icon = get_icon_svg("CheckCircle" if is_live else "AlertCircle", size=12)
    pill_label = html.escape(badge_text or ("Model Pipeline Ready" if is_live else "Setup Required"))

    st.markdown(
        f"""
        <div class="cs-header">
            <div class="cs-header-left">
                <div class="cs-header-icon">{icon_svg}</div>
                <div>
                    <h1>{safe_title}</h1>
                    <p>{safe_subtitle}</p>
                </div>
            </div>
            <div>
                <span class="cs-pill {pill_cls}">{pill_icon}<span>{pill_label}</span></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(kicker: str, title: str, description: str = "") -> None:
    """Render a clean section kicker + title block."""
    desc_html = f'<p class="cs-section-desc">{html.escape(description)}</p>' if description else ""
    st.markdown(
        f"""
        <div style="margin: 0.35rem 0 0.75rem 0;">
            <div class="cs-section-kicker">{html.escape(kicker)}</div>
            <h2 class="cs-section-title">{html.escape(title)}</h2>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_banner(title: str, message: str, icon_name: str = "Info") -> None:
    """Render a restrained left-accented info banner."""
    icon_svg = get_icon_svg(icon_name, size=16, color="#10B981")
    st.markdown(
        f"""
        <div class="cs-banner info">
            <div style="margin-top: 1px;">{icon_svg}</div>
            <div><strong style="color: #E5E9F0;">{html.escape(title)}</strong> &mdash; {html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mock_banner(title: str, message: str) -> None:
    """Render a warning banner for missing artifacts or setup requirements."""
    icon_svg = get_icon_svg("AlertCircle", size=16, color="#F59E0B")
    st.markdown(
        f"""
        <div class="cs-banner warning">
            <div style="margin-top: 1px;">{icon_svg}</div>
            <div><strong style="color: #FBBF24;">{html.escape(title)}</strong> &mdash; {html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str,
    icon_name: str = "Activity",
    accent: str = "emerald",
) -> None:
    """Render a clean tabular-numeric fintech KPI card."""
    color_map = {
        "emerald": "#10B981",
        "silver": "#C0C8D4",
        "neutral": "#C0C8D4",
        "indigo": "#C0C8D4",
        "sky": "#C0C8D4",
        "amber": "#F59E0B",
        "crimson": "#F43F5E",
        "rose": "#F43F5E",
    }
    icon_color = color_map.get(accent, "#10B981")
    icon_svg = get_icon_svg(icon_name, size=15, color=icon_color)

    st.markdown(
        f"""
        <div class="cs-kpi">
            <div>
                <div class="cs-kpi-top">
                    <span class="cs-kpi-label">{html.escape(label)}</span>
                    <div class="cs-kpi-icon">{icon_svg}</div>
                </div>
                <div class="cs-kpi-value">{html.escape(value)}</div>
            </div>
            <div class="cs-kpi-sub">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_rows(rows: list[tuple[str, str]]) -> str:
    """Return HTML markup for crisp key-value financial stat rows."""
    html_rows = []
    for k, v in rows:
        html_rows.append(
            f'<div class="cs-stat-row">'
            f'<span class="cs-stat-key">{html.escape(str(k))}</span>'
            f'<span class="cs-stat-val">{html.escape(str(v))}</span>'
            f"</div>"
        )
    return "".join(html_rows)
