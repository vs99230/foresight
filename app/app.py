"""Streamlit dashboard for the FORESIGHT forecasting and inventory-risk workflow."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.forecast import run_forecast_workflow
from src.risk import run_risk_workflow


DEFAULT_FORECAST_DIR = PROJECT_ROOT / "data" / "processed" / "forecast"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
FORECAST_FILE_NAME = "forecast.csv"
RISK_FILE_NAME = "inventory_risk.csv"
CSV_MIME_TYPE = "text/csv"
RISK_LEVEL_ORDER = ["critical", "high", "medium", "low"]

THEME_COLORS = {
    "bg": "#0F172A",
    "panel": "#1E293B",
    "accent": "#3B82F6",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
}


@st.cache_data(show_spinner=False)
def load_forecast_data(output_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the forecast CSV if it exists, otherwise run the forecasting workflow."""
    output_path = Path(output_dir) if output_dir is not None else DEFAULT_FORECAST_DIR
    forecast_csv = output_path / FORECAST_FILE_NAME
    if not forecast_csv.exists():
        run_forecast_workflow(output_dir=output_path)
    if not forecast_csv.exists():
        return pd.DataFrame(columns=["sku_id", "forecast_week", "forecast_units", "model_type"])
    return pd.read_csv(forecast_csv)


@st.cache_data(show_spinner=False)
def load_risk_data(output_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the risk CSV if it exists, otherwise run the risk workflow."""
    output_path = Path(output_dir) if output_dir is not None else DEFAULT_REPORT_DIR
    risk_csv = output_path / RISK_FILE_NAME
    if not risk_csv.exists():
        run_risk_workflow(output_dir=output_path)
    if not risk_csv.exists():
        return pd.DataFrame(columns=["sku_id", "risk_level", "risk_score", "days_of_cover"])
    return pd.read_csv(risk_csv)


def _apply_theme() -> None:
    """Apply a modern enterprise-style theme to the Streamlit app."""
    st.markdown(
        f"""
        <style>
        :root {{
            --bg: {THEME_COLORS['bg']};
            --panel: {THEME_COLORS['panel']};
            --accent: {THEME_COLORS['accent']};
            --success: {THEME_COLORS['success']};
            --warning: {THEME_COLORS['warning']};
            --danger: {THEME_COLORS['danger']};
            --text: {THEME_COLORS['text']};
            --muted: {THEME_COLORS['muted']};
        }}
        .stApp {{ background: var(--bg); color: var(--text); }}
        .block-container {{ padding-top: 1rem; padding-bottom: 2rem; }}
        div[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #111827 0%, #1F2937 100%); }}
        .stMetric {{ background: var(--panel); border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 0.8rem 1rem; box-shadow: 0 8px 24px rgba(0,0,0,0.25); }}
        .card {{ background: var(--panel); border-radius: 16px; padding: 1rem 1.2rem; box-shadow: 0 8px 24px rgba(0,0,0,0.20); border: 1px solid rgba(255,255,255,0.06); }} 
        .kpi-title {{ color: var(--muted); font-size: 0.9rem; margin-bottom: 0.4rem; }}
        .kpi-value {{ font-size: 1.45rem; font-weight: 700; color: var(--text); }}
        .kpi-caption {{ color: var(--muted); font-size: 0.8rem; margin-top: 0.25rem; }}
        .section-title {{ font-size: 1.12rem; font-weight: 700; color: var(--text); margin-bottom: 0.5rem; }}
        .dashboard-header {{ margin-top: 0.25rem; margin-bottom: 1.2rem; padding: 1rem 1.15rem; }}
        .tiny {{ color: var(--muted); font-size: 0.85rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    """Render the premium dashboard header."""
    now = datetime.now().strftime("%b %d, %Y")
    current_time = datetime.now().strftime("%I:%M %p")
    st.markdown(
        f"""
        <div class="card dashboard-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem;">
                <div>
                    <div style="font-size:1.7rem; font-weight:800; color:#FFFFFF;">Foresight AI</div>
                    <div style="font-size:0.95rem; color:{THEME_COLORS['muted']};">Inventory Forecast & Risk Analytics</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.9rem; color:{THEME_COLORS['muted']};">Current Date</div>
                    <div style="font-size:1rem; font-weight:600; color:#FFFFFF;">{now}</div>
                    <div style="font-size:0.9rem; color:{THEME_COLORS['muted']};">Last Updated {current_time}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(forecast_df: pd.DataFrame, risk_df: pd.DataFrame) -> tuple[str, str, object, int]:
    """Render the sidebar filters and controls."""
    with st.sidebar:
        st.markdown("### 🧭 Navigation")
        st.markdown("- Overview")
        st.markdown("- Forecast")
        st.markdown("- Risk")
        st.markdown("- Downloads")
        st.divider()

        st.markdown("### 🎛️ Controls")
        selected_sku = st.selectbox("SKU", options=["All", *sorted(forecast_df["sku_id"].dropna().astype(str).unique())], key="sidebar_sku")
        selected_risk = st.selectbox("Risk Level", options=["All", "critical", "high", "medium", "low"], key="sidebar_risk")
        selected_date = st.date_input("Date", value=None, key="sidebar_date")
        horizon = st.selectbox("Forecast Horizon", options=[3, 4, 6, 8], index=1, key="sidebar_horizon")
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.divider()

        st.markdown("### ⬇️ Download Center")
        st.download_button(
            label="Forecast CSV",
            data=forecast_df.to_csv(index=False).encode("utf-8"),
            file_name="forecast.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            label="Risk Report CSV",
            data=risk_df.to_csv(index=False).encode("utf-8"),
            file_name="inventory_risk.csv",
            mime="text/csv",
            use_container_width=True,
        )
        return selected_sku, selected_risk, selected_date, horizon


def _metric_card(title: str, value: str, caption: str, accent: str, icon: str) -> None:
    """Render a polished KPI card."""
    st.markdown(
        f"""
        <div class="card" style="margin-bottom: 0.8rem; min-height: 130px;">
            <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                <div>
                    <div class="kpi-title">{title}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-caption">{caption}</div>
                </div>
                <div style="background:{accent}; color:white; border-radius:12px; padding:0.6rem; font-size:1.1rem;">{icon}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_interactive_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    chart_type: str = "line",
    color_col: str | None = None,
) -> Any | None:
    """Create a Plotly chart after validating the required columns and data."""
    if df is None or df.empty:
        st.warning(f"No data available to plot {title}.")
        return None

    if x_col not in df.columns or y_col not in df.columns:
        st.warning(f"Missing required columns for {title}: {x_col}, {y_col}.")
        return None

    plot_df = df[[x_col, y_col]].copy()
    plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[x_col, y_col])

    if plot_df.empty:
        st.warning(f"No usable values are available for {title}.")
        return None

    if chart_type == "bar":
        color_column = color_col or x_col
        fig = px.bar(plot_df, x=x_col, y=y_col, color=color_column, title=title)
    elif chart_type == "pie":
        fig = px.pie(plot_df, names=x_col, values=y_col, title=title)
    else:
        fig = px.line(plot_df, x=x_col, y=y_col, markers=True, title=title)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        font={"color": "#E2E8F0"},
        title_x=0.05,
    )
    fig.update_traces(marker={"line": {"color": "#3B82F6", "width": 1}})
    return fig


def build_dashboard() -> None:
    """Render the Streamlit dashboard UI."""
    st.set_page_config(page_title="FORESIGHT Dashboard", page_icon="📈", layout="wide")
    _apply_theme()
    _render_header()
    st.markdown("<div style='height: 0.35rem'></div>", unsafe_allow_html=True)

    forecast_df = load_forecast_data(DEFAULT_FORECAST_DIR)
    risk_df = load_risk_data(DEFAULT_REPORT_DIR)

    if forecast_df.empty:
        st.warning("No forecast output was found. The workflow is generating a fresh forecast now.")
        forecast_df = load_forecast_data(DEFAULT_FORECAST_DIR)

    if risk_df.empty:
        st.warning("No risk report was found. The workflow is generating a new risk summary now.")
        risk_df = load_risk_data(DEFAULT_REPORT_DIR)

    if "forecast_week" in forecast_df.columns:
        forecast_df["forecast_week"] = pd.to_datetime(forecast_df["forecast_week"], errors="coerce")
    if "date" in risk_df.columns:
        risk_df["date"] = pd.to_datetime(risk_df["date"], errors="coerce")

    selected_sku, selected_risk, selected_date, _ = _render_sidebar(forecast_df, risk_df)

    filtered_risk = risk_df.copy()
    if selected_sku != "All":
        filtered_risk = filtered_risk[filtered_risk["sku_id"].astype(str) == selected_sku]
    if selected_risk != "All":
        filtered_risk = filtered_risk[filtered_risk["risk_level"].astype(str) == selected_risk]
    if selected_date is not None:
        filtered_risk = filtered_risk[filtered_risk["date"].dt.date == selected_date]

    st.markdown("<div class='section-title'>📊 Executive Overview</div>", unsafe_allow_html=True)
    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        _metric_card("Total SKUs", f"{forecast_df['sku_id'].nunique():,}", "Tracked inventory items", THEME_COLORS["accent"], "📦")
    with kpi_cols[1]:
        _metric_card("Critical Risk", f"{(filtered_risk['risk_level'] == 'critical').sum():,}", "Immediate action needed", THEME_COLORS["danger"], "🚨")
    with kpi_cols[2]:
        _metric_card("High Risk", f"{(filtered_risk['risk_level'] == 'high').sum():,}", "Elevated exposure", THEME_COLORS["warning"], "⚠️")
    with kpi_cols[3]:
        _metric_card("Avg Forecast", f"{forecast_df['forecast_units'].mean():,.1f}", "Average weekly demand", THEME_COLORS["success"], "📈")

    second_row = st.columns(4)
    with second_row[0]:
        _metric_card("Avg Days of Cover", f"{filtered_risk['days_of_cover'].mean():,.1f}", "Coverage visibility", THEME_COLORS["accent"], "🧱")
    with second_row[1]:
        avg_inventory = filtered_risk["total_available"].mean() if "total_available" in filtered_risk.columns else 0
        _metric_card("Avg Inventory", f"{avg_inventory:,.1f}", "Inventory on hand", THEME_COLORS["success"], "🏭")
    with second_row[2]:
        total_forecast = forecast_df["forecast_units"].sum() if "forecast_units" in forecast_df.columns else 0
        _metric_card("Total Forecast Demand", f"{total_forecast:,.1f}", "Projected units", THEME_COLORS["warning"], "📊")
    with second_row[3]:
        health_score = max(0, 100 - int((filtered_risk["risk_score"].mean() if not filtered_risk.empty else 0) * 100))
        _metric_card("Inventory Health Score", f"{health_score}%", "Overall readiness", THEME_COLORS["success"], "✅")

    st.markdown("<div class='section-title'>📈 Forecast Intelligence</div>", unsafe_allow_html=True)
    forecast_cols = st.columns(2)
    with forecast_cols[0]:
        if "forecast_week" in forecast_df.columns and "forecast_units" in forecast_df.columns:
            weekly = forecast_df.groupby("forecast_week")["forecast_units"].sum().reset_index()
            trend_fig = _build_interactive_chart(weekly, "forecast_week", "forecast_units", "Forecast Trend Line")
            if trend_fig is not None:
                st.plotly_chart(trend_fig, use_container_width=True)
            else:
                st.info("Forecast trend data is not available yet.")
        else:
            st.info("Forecast data is not available yet.")
    with forecast_cols[1]:
        if "sku_id" in forecast_df.columns and "forecast_units" in forecast_df.columns:
            top_forecast = (
                forecast_df.groupby("sku_id")["forecast_units"]
                .sum()
                .reset_index()
                .sort_values("forecast_units", ascending=False)
                .head(10)
            )
            top_fig = _build_interactive_chart(top_forecast, "sku_id", "forecast_units", "Top 10 Forecast Demand", chart_type="bar")
            if top_fig is not None:
                st.plotly_chart(top_fig, use_container_width=True)
            else:
                st.info("Forecast demand data is not available yet.")
        else:
            st.info("Forecast demand data is not available yet.")

    risk_cols = st.columns(2)
    with risk_cols[0]:
        if "risk_level" in filtered_risk.columns:
            risk_distribution = (
                filtered_risk["risk_level"]
                .fillna("low")
                .astype(str)
                .str.lower()
                .value_counts()
                .reindex(RISK_LEVEL_ORDER, fill_value=0)
            )
            chart_df = risk_distribution.rename_axis("risk_level").reset_index(name="count")
            if {"risk_level", "count"}.issubset(chart_df.columns):
                pie_fig = _build_interactive_chart(chart_df, "risk_level", "count", "Risk Distribution", chart_type="pie")
                if pie_fig is not None:
                    pie_fig.update_traces(marker={"colors": [THEME_COLORS["danger"], THEME_COLORS["warning"], THEME_COLORS["accent"], THEME_COLORS["success"]]})
                    st.plotly_chart(pie_fig, use_container_width=True)
                else:
                    st.warning("The pie chart could not be rendered.")
            else:
                st.warning("The risk distribution chart is missing the expected columns.")
        else:
            st.warning("The risk data is missing the required 'risk_level' column.")
    with risk_cols[1]:
        if "risk_level" in filtered_risk.columns:
            bar_fig = _build_interactive_chart(chart_df if "chart_df" in locals() else pd.DataFrame(), "risk_level", "count", "Risk Distribution by Level", chart_type="bar", color_col="risk_level")
            if bar_fig is not None:
                st.plotly_chart(bar_fig, use_container_width=True)
            else:
                st.warning("The risk bar chart could not be rendered.")
        else:
            st.warning("The risk data is missing the required 'risk_level' column.")

    st.markdown("<div class='section-title'>🧠 Risk Analytics</div>", unsafe_allow_html=True)
    analytics_cols = st.columns(4)
    with analytics_cols[0]:
        _metric_card("Critical SKUs", f"{(filtered_risk['risk_level'] == 'critical').sum():,}", "Critical watchlist", THEME_COLORS["danger"], "🔴")
    with analytics_cols[1]:
        _metric_card("High Risk SKUs", f"{(filtered_risk['risk_level'] == 'high').sum():,}", "Prominent exposure", THEME_COLORS["warning"], "🟠")
    with analytics_cols[2]:
        _metric_card("Medium Risk SKUs", f"{(filtered_risk['risk_level'] == 'medium').sum():,}", "Monitor closely", THEME_COLORS["accent"], "🟡")
    with analytics_cols[3]:
        _metric_card("Low Risk SKUs", f"{(filtered_risk['risk_level'] == 'low').sum():,}", "Stable inventory", THEME_COLORS["success"], "🟢")

    st.markdown("<div class='section-title'>📋 Inventory Table</div>", unsafe_allow_html=True)
    display_table = filtered_risk.copy()
    if display_table.empty:
        display_table = pd.DataFrame(columns=["sku_id", "risk_level", "risk_score", "days_of_cover", "coverage_gap", "date"])
    display_table = display_table[[col for col in ["sku_id", "risk_level", "risk_score", "days_of_cover", "coverage_gap", "date"] if col in display_table.columns]]
    display_table = display_table.sort_values(["risk_score", "days_of_cover"], ascending=[False, True])
    st.dataframe(
        display_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "risk_score": st.column_config.NumberColumn("Risk Score", format="%.2f"),
            "days_of_cover": st.column_config.NumberColumn("Days of Cover", format="%.2f"),
        },
    )

    st.markdown("<div class='section-title'>⬇️ Download Center</div>", unsafe_allow_html=True)
    download_cols = st.columns(4)
    with download_cols[0]:
        st.download_button("Forecast CSV", forecast_df.to_csv(index=False).encode("utf-8"), "forecast.csv", "text/csv", use_container_width=True)
    with download_cols[1]:
        st.download_button("Risk Report CSV", risk_df.to_csv(index=False).encode("utf-8"), "inventory_risk.csv", "text/csv", use_container_width=True)
    with download_cols[2]:
        st.download_button("Weekly Dataset", forecast_df.to_csv(index=False).encode("utf-8"), "weekly_dataset.csv", "text/csv", use_container_width=True)
    with download_cols[3]:
        st.download_button("Summary Report", risk_df.to_csv(index=False).encode("utf-8"), "summary_report.csv", "text/csv", use_container_width=True)


def main() -> None:
    """Entry point for running the Streamlit dashboard."""
    build_dashboard()


if __name__ == "__main__":
    main()
