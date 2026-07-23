"""Inventory risk analysis for FORESIGHT.

This module evaluates SKU-level inventory exposure using the processed
analysis-ready dataset. It computes demand-based coverage, identifies likely
stockout candidates, and exports both CSV and JSON summaries for downstream
reporting or dashboard use.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("foresight.risk")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class RiskAnalysisError(RuntimeError):
    """Raised when inventory-risk analysis cannot be completed."""


@dataclass(slots=True)
class RiskConfig:
    """Configuration for inventory risk scoring and exports."""

    demand_window: int = 7
    low_coverage_days: float = 7.0
    critical_coverage_days: float = 3.0
    min_history_days: int = 7
    output_dir: str | Path = "reports"
    csv_filename: str = "inventory_risk.csv"
    json_filename: str = "inventory_risk.json"


def _resolve_project_root() -> Path:
    """Return the repository root for project-relative paths."""
    return Path(__file__).resolve().parent.parent


def _resolve_data_path(data_path: str | Path | None = None) -> Path:
    """Resolve the processed dataset path, preferring the project data folder."""
    if data_path is not None:
        path = Path(data_path)
        return path if path.is_absolute() else _resolve_project_root() / path

    project_root = _resolve_project_root()
    for candidate in [
        project_root / "data" / "processed" / "analysis_ready.csv",
        project_root / "data" / "processed" / "analysis_ready.parquet",
    ]:
        if candidate.exists():
            return candidate

    raise RiskAnalysisError(
        "No processed analysis dataset was found. Run the pipeline first to generate analysis_ready.csv."
    )


def load_analysis_frame(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load the processed analysis dataset used for risk scoring."""
    path = _resolve_data_path(data_path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def validate_risk_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the incoming data and coerce required columns to usable types."""
    required_columns = {
        "sku_id",
        "date",
        "units_sold",
        "on_hand_units",
        "on_order_units",
        "reorder_point",
    }
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise RiskAnalysisError(
            f"Risk analysis is missing required columns: {sorted(missing_columns)}"
        )

    cleaned = frame.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    numeric_columns = ["units_sold", "on_hand_units", "on_order_units", "reorder_point"]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=["date", "sku_id"]).sort_values(["sku_id", "date"])
    cleaned = cleaned.reset_index(drop=True)
    return cleaned


def _recent_average_demand(series: pd.Series, window: int) -> float:
    """Return the average demand over the most recent window of observations."""
    observed = series.dropna().tail(max(window, 1))
    if observed.empty:
        return 0.0
    return float(observed.mean())


def _classify_risk_level(
    days_of_cover: float,
    total_available: float,
    reorder_point: float,
    config: RiskConfig,
) -> str:
    """Classify the SKU into a simple risk band."""
    if days_of_cover <= config.critical_coverage_days:
        return "critical"
    if days_of_cover <= config.low_coverage_days:
        return "high"
    if total_available <= reorder_point:
        return "medium"
    return "low"


def _score_risk_level(risk_level: str, days_of_cover: float, config: RiskConfig) -> float:
    """Translate the risk band into a bounded score between 0 and 1."""
    base_score = max(0.0, min(1.0, 1.0 - (days_of_cover / max(config.low_coverage_days, 1e-6))))
    if risk_level == "low":
        return max(base_score, 0.0)
    if risk_level == "medium":
        return max(base_score, 0.25)
    return max(base_score, 0.6)


def _build_sku_risk_row(sku_id: Any, sku_frame: pd.DataFrame, config: RiskConfig) -> dict[str, Any]:
    """Create a single risk record for one SKU."""
    latest = sku_frame.iloc[-1]
    latest_date = latest.get("date")
    recent_demand = _recent_average_demand(sku_frame["units_sold"], config.demand_window)
    daily_demand = max(recent_demand, 1e-6)

    on_hand = float(latest.get("on_hand_units", 0.0) or 0.0)
    on_order = float(latest.get("on_order_units", 0.0) or 0.0)
    total_available = float(latest.get("total_available", on_hand + on_order) or 0.0)
    reorder_point = float(latest.get("reorder_point", 0.0) or 0.0)
    days_of_cover = total_available / daily_demand if daily_demand else float("inf")
    coverage_gap = max(reorder_point - total_available, 0.0)
    risk_level = _classify_risk_level(days_of_cover, total_available, reorder_point, config)
    risk_score = _score_risk_level(risk_level, days_of_cover, config)

    return {
        "sku_id": str(sku_id),
        "date": latest_date.strftime("%Y-%m-%d") if pd.notna(latest_date) else None,
        "on_hand_units": on_hand,
        "on_order_units": on_order,
        "total_available": total_available,
        "reorder_point": reorder_point,
        "recent_avg_daily_demand": recent_demand,
        "days_of_cover": round(days_of_cover, 2),
        "coverage_gap": round(coverage_gap, 2),
        "risk_level": risk_level,
        "risk_score": round(risk_score, 2),
    }


def build_risk_frame(frame: pd.DataFrame, config: RiskConfig | None = None) -> pd.DataFrame:
    """Build a SKU-level inventory risk summary from the analysis-ready dataset."""
    config = config or RiskConfig()
    validated = validate_risk_inputs(frame)

    rows: list[dict[str, Any]] = []
    for sku_id, sku_frame in validated.groupby("sku_id", sort=True):
        sku_frame = sku_frame.sort_values("date").copy()
        if len(sku_frame) < config.min_history_days:
            logger.info("Skipping SKU %s because history is too short", sku_id)
            continue
        rows.append(_build_sku_risk_row(sku_id, sku_frame, config))

    if not rows:
        return pd.DataFrame(
            columns=[
                "sku_id",
                "date",
                "on_hand_units",
                "on_order_units",
                "total_available",
                "reorder_point",
                "recent_avg_daily_demand",
                "days_of_cover",
                "coverage_gap",
                "risk_level",
                "risk_score",
            ]
        )

    risk_frame = pd.DataFrame(rows)
    risk_frame = risk_frame.sort_values(["risk_score", "days_of_cover"], ascending=[False, True])
    risk_frame = risk_frame.reset_index(drop=True)
    return risk_frame


def export_risk_outputs(
    risk_frame: pd.DataFrame,
    output_dir: str | Path | None = None,
    csv_filename: str | None = None,
    json_filename: str | None = None,
) -> tuple[Path, Path]:
    """Export the risk analysis as CSV and JSON files."""
    target_dir = Path(output_dir or (Path(_resolve_project_root()) / "reports"))
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_path = target_dir / (csv_filename or "inventory_risk.csv")
    json_path = target_dir / (json_filename or "inventory_risk.json")

    risk_frame.to_csv(csv_path, index=False)
    risk_frame.to_json(json_path, orient="records", indent=2)
    logger.info("Exported inventory risk report to %s and %s", csv_path, json_path)
    return csv_path, json_path


def run_risk_workflow(
    data_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    config: RiskConfig | None = None,
) -> tuple[pd.DataFrame, Path, Path]:
    """Load, analyze, and export inventory risk data in one step."""
    config = config or RiskConfig()
    frame = load_analysis_frame(data_path)
    risk_frame = build_risk_frame(frame, config)
    csv_path, json_path = export_risk_outputs(
        risk_frame,
        output_dir=output_dir or config.output_dir,
        csv_filename=config.csv_filename,
        json_filename=config.json_filename,
    )
    logger.info("Risk workflow completed with %s SKU records", len(risk_frame))
    return risk_frame, csv_path, json_path


if __name__ == "__main__":
    try:
        result, csv_path, json_path = run_risk_workflow()
        print(result.head(10).to_string(index=False))
        print(f"Saved {len(result)} risk rows to {csv_path} and {json_path}")
    except Exception as exc:  # pragma: no cover - CLI safety
        logger.exception("Risk analysis failed: %s", exc)
        raise
