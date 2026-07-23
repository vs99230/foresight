"""Production-grade demand forecasting utilities for FORESIGHT.

This module provides a small but robust forecasting workflow that can work
with the processed analysis-ready dataset produced by the pipeline. It covers:
- weekly aggregation from daily sales data
- feature engineering for demand forecasting
- baseline and regression-based forecasting
- time-series cross validation and rolling backtesting
- forecast generation and persistence
- visualization helpers and error handling
"""
from __future__ import annotations
import logging
import pickle
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # pragma: no cover - optional dependency
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - optional dependency
    plt = None

warnings.filterwarnings("ignore")

logger = logging.getLogger("foresight.forecast")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class ForecastError(RuntimeError):
    """Raised when the forecasting workflow cannot be completed."""


@dataclass(slots=True)
class ForecastConfig:
    """Configuration for the forecasting workflow."""

    horizon: int = 4
    min_history_weeks: int = 16
    initial_train_weeks: int = 24
    feature_columns: tuple[str, ...] = (
        "lag_1",
        "lag_2",
        "lag_4",
        "lag_8",
        "roll_mean_4",
        "roll_mean_8",
        "week_of_year",
        "promo_flag",
        "price_ratio",
        "inventory_coverage",
    )
    target_column: str = "units_sold"


class BaselineForecaster:
    """Simple fallback forecaster that repeats the latest observed value."""

    def __init__(self) -> None:
        self.last_value: float = 0.0

    def fit(self, history: np.ndarray) -> "BaselineForecaster":
        self.last_value = float(np.nanmean(history[-3:])) if len(history) else 0.0
        return self

    def predict(self, horizon: int) -> np.ndarray:
        return np.full(horizon, self.last_value, dtype=float)


class LinearRegressionForecaster:
    """Small linear regression forecaster backed by numpy."""

    def __init__(self, feature_columns: list[str] | tuple[str, ...] | None = None) -> None:
        self.feature_columns = list(feature_columns or [])
        self.weights: np.ndarray | None = None
        self.intercept: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionForecaster":
        if len(X) == 0:
            raise ForecastError("Cannot fit a model without training rows")
        design_matrix = np.column_stack([np.ones(len(X)), X])
        weights, _, _, _ = np.linalg.lstsq(design_matrix, y, rcond=None)
        self.intercept = float(weights[0])
        self.weights = weights[1:].astype(float)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise ForecastError("Model has not been fitted")
        design_matrix = np.column_stack([np.ones(len(X)), X])
        return design_matrix @ np.concatenate([[self.intercept], self.weights])

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_columns": self.feature_columns,
            "weights": self.weights.tolist() if self.weights is not None else [],
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LinearRegressionForecaster":
        model = cls(feature_columns=payload.get("feature_columns", []))
        model.weights = np.array(payload.get("weights", []), dtype=float)
        model.intercept = float(payload.get("intercept", 0.0))
        return model


def _resolve_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_data_path(data_path: str | Path | None = None) -> Path:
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
    raise ForecastError("No processed forecast dataset found. Run the pipeline first.")


def load_analysis_frame(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load the analysis-ready dataframe used for forecasting."""

    path = _resolve_data_path(data_path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def build_weekly_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the daily dataset to a weekly dataset suitable for forecasting."""

    required_columns = {"date", "sku_id", "units_sold"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ForecastError(f"Input data is missing required columns: {sorted(missing)}")

    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date", "sku_id"]).sort_values(["sku_id", "date"]).reset_index(drop=True)

    frame["week_start"] = frame["date"].dt.to_period("W-MON").dt.to_timestamp()
    frame["week_of_year"] = frame["date"].dt.isocalendar().week.astype(int)
    frame["month"] = frame["date"].dt.month

    aggregations: dict[str, Any] = {
        "units_sold": ("units_sold", "sum"),
        "promo_flag": ("promo_flag", "max"),
        "unit_price": ("unit_price", "mean"),
        "revenue": ("revenue", "sum"),
        "on_hand_units": ("on_hand_units", "mean"),
        "on_order_units": ("on_order_units", "mean"),
        "reorder_point": ("reorder_point", "mean"),
        "days_of_cover": ("days_of_cover", "mean"),
    }

    if "list_price" in frame.columns:
        aggregations["list_price"] = ("list_price", "mean")
    if "category" in frame.columns:
        aggregations["category"] = ("category", "first")
    if "week_of_year" in frame.columns:
        aggregations["week_of_year"] = ("week_of_year", "first")
    if "month" in frame.columns:
        aggregations["month"] = ("month", "first")
    if "is_holiday" in frame.columns:
        aggregations["is_holiday"] = ("is_holiday", "max")

    weekly = (
        frame.groupby(["sku_id", "week_start"], as_index=False)
        .agg(**aggregations)
    )

    weekly = weekly.sort_values(["sku_id", "week_start"]).reset_index(drop=True)
    weekly["price_ratio"] = (
        weekly["unit_price"].div(weekly["list_price"].replace(0, np.nan)).fillna(1.0)
        if "list_price" in weekly.columns
        else 1.0
    )

    weekly["inventory_coverage"] = (
        (weekly["on_hand_units"].fillna(0) + weekly["on_order_units"].fillna(0))
        / np.maximum(weekly.groupby("sku_id")["units_sold"].transform("shift").fillna(1), 1)
    )

    weekly["inventory_coverage"] = weekly["inventory_coverage"].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    weekly["promo_flag"] = weekly["promo_flag"].fillna(0).astype(int)
    weekly["week_of_year"] = weekly["week_of_year"].fillna(weekly["week_start"].dt.isocalendar().week.astype(int))
    weekly["month"] = weekly["month"].fillna(weekly["week_start"].dt.month)
    return weekly


def add_forecast_features(weekly_df: pd.DataFrame, config: ForecastConfig | None = None) -> pd.DataFrame:
    """Engineer lag, rolling, promo and inventory features for the weekly series."""

    config = config or ForecastConfig()
    frame = weekly_df.sort_values(["sku_id", "week_start"]).copy().reset_index(drop=True)
    frame["lag_1"] = frame.groupby("sku_id")[config.target_column].shift(1)
    frame["lag_2"] = frame.groupby("sku_id")[config.target_column].shift(2)
    frame["lag_4"] = frame.groupby("sku_id")[config.target_column].shift(4)
    frame["lag_8"] = frame.groupby("sku_id")[config.target_column].shift(8)

    group = frame.groupby("sku_id")[config.target_column]
    frame["roll_mean_4"] = group.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    frame["roll_mean_8"] = group.transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    frame["roll_std_4"] = group.transform(lambda s: s.shift(1).rolling(4, min_periods=2).std().fillna(0))
    frame["roll_std_8"] = group.transform(lambda s: s.shift(1).rolling(8, min_periods=2).std().fillna(0))

    frame["trend"] = frame.groupby("sku_id").cumcount()
    frame["promo_flag"] = frame["promo_flag"].fillna(0).astype(int)
    frame["price_ratio"] = frame["price_ratio"].fillna(1.0)
    frame["inventory_coverage"] = frame["inventory_coverage"].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    frame["week_of_year"] = frame["week_of_year"].fillna(frame["week_start"].dt.isocalendar().week.astype(int))
    frame["month"] = frame["month"].fillna(frame["week_start"].dt.month)

    feature_columns = [col for col in config.feature_columns if col in frame.columns]
    missing = [col for col in config.feature_columns if col not in frame.columns]
    if missing:
        raise ForecastError(f"Feature engineering is missing columns: {missing}")

    frame["feature_vector"] = frame[feature_columns].apply(lambda row: row.to_numpy(dtype=float), axis=1)
    return frame


def _train_single_sku_model(
    sku_frame: pd.DataFrame,
    config: ForecastConfig,
    *,
    ensure_features: bool = True,
) -> tuple[object, np.ndarray]:
    feature_columns = list(config.feature_columns)
    enriched_frame = sku_frame.copy()
    if ensure_features and not all(column in enriched_frame.columns for column in feature_columns):
        enriched_frame = add_forecast_features(enriched_frame, config)
    elif not ensure_features and not all(column in enriched_frame.columns for column in feature_columns):
        raise ForecastError(f"Training frame is missing required feature columns: {feature_columns}")

    training_frame = enriched_frame.dropna(subset=[config.target_column, *feature_columns]).copy()
    training_frame = training_frame.tail(max(config.min_history_weeks, 12))
    if len(training_frame) < 8:
        return BaselineForecaster().fit(training_frame[config.target_column].to_numpy(dtype=float)), np.array([])

    X = training_frame[feature_columns].to_numpy(dtype=float)
    y = training_frame[config.target_column].to_numpy(dtype=float)
    model = LinearRegressionForecaster(feature_columns=feature_columns)
    model.fit(X, y)
    return model, X


def train_model_bundle(weekly_df: pd.DataFrame, config: ForecastConfig | None = None) -> dict[str, Any]:
    """Train one lightweight model per SKU and return a bundle that can be persisted."""

    config = config or ForecastConfig()
    feature_frame = add_forecast_features(weekly_df, config)
    feature_frame = feature_frame.dropna(subset=[config.target_column, *config.feature_columns]).copy()

    models: dict[str, Any] = {}
    for sku_id, sku_frame in feature_frame.groupby("sku_id", sort=True):
        if len(sku_frame) < config.min_history_weeks:
            logger.warning("Skipping SKU %s because it does not have enough history", sku_id)
            continue
        model, _ = _train_single_sku_model(sku_frame, config)
        models[str(sku_id)] = {
            "model_type": model.__class__.__name__,
            "model": model.to_dict() if hasattr(model, "to_dict") else model,
            "history_weeks": int(len(sku_frame)),
        }

    return {
        "config": asdict(config),
        "feature_columns": list(config.feature_columns),
        "models": models,
        "weekly_frame": feature_frame,
    }


def _recursive_forecast(history: pd.DataFrame, horizon: int, model: Any, config: ForecastConfig) -> list[float]:
    history = history.sort_values("week_start").copy()
    predictions: list[float] = []
    current_history = history.copy()

    for _ in range(horizon):
        latest = current_history.iloc[-1]
        feature_row = {
            "lag_1": float(current_history[config.target_column].iloc[-1]) if len(current_history) else 0.0,
            "lag_2": float(current_history[config.target_column].iloc[-2]) if len(current_history) > 1 else 0.0,
            "lag_4": float(current_history[config.target_column].iloc[-4]) if len(current_history) > 3 else 0.0,
            "lag_8": float(current_history[config.target_column].iloc[-8]) if len(current_history) > 7 else 0.0,
            "roll_mean_4": float(current_history[config.target_column].tail(4).mean()) if len(current_history) else 0.0,
            "roll_mean_8": float(current_history[config.target_column].tail(8).mean()) if len(current_history) else 0.0,
            "week_of_year": int(latest.get("week_of_year", 1)),
            "promo_flag": int(latest.get("promo_flag", 0)),
            "price_ratio": float(latest.get("price_ratio", 1.0)),
            "inventory_coverage": float(latest.get("inventory_coverage", 1.0)),
        }
        if hasattr(model, "predict"):
            prediction = float(model.predict(np.array([list(feature_row.values())], dtype=float))[0])
        else:
            prediction = float(model.predict(horizon=1)[0])
        predictions.append(max(prediction, 0.0))
        current_history = pd.concat(
            [current_history, pd.DataFrame([{"week_start": latest["week_start"] + pd.Timedelta(days=7), **feature_row, config.target_column: prediction}])],
            ignore_index=True,
        )
    return predictions


def generate_forecast_frame(bundle: dict[str, Any], horizon: int | None = None, config: ForecastConfig | None = None) -> pd.DataFrame:
    """Generate a forecast dataframe for each SKU using the trained model bundle."""

    config = config or ForecastConfig()
    horizon = horizon or config.horizon
    weekly_frame = bundle["weekly_frame"].copy()
    forecasts: list[dict[str, Any]] = []

    for sku_id, sku_frame in weekly_frame.groupby("sku_id", sort=True):
        sku_history = sku_frame.sort_values("week_start").copy()
        model_payload = bundle["models"].get(str(sku_id))
        if not model_payload:
            continue
        model = LinearRegressionForecaster.from_dict(model_payload["model"]) if model_payload["model_type"] == "LinearRegressionForecaster" else BaselineForecaster()
        predictions = _recursive_forecast(sku_history, horizon, model, config)
        for idx, value in enumerate(predictions, start=1):
            forecasts.append(
                {
                    "sku_id": str(sku_id),
                    "forecast_week": sku_history["week_start"].iloc[-1] + pd.Timedelta(days=7 * idx),
                    "forecast_units": float(max(value, 0.0)),
                    "model_type": model_payload["model_type"],
                }
            )

    if not forecasts:
        return pd.DataFrame(columns=["sku_id", "forecast_week", "forecast_units", "model_type"])
    return pd.DataFrame(forecasts).sort_values(["sku_id", "forecast_week"]).reset_index(drop=True)


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute MAPE, WAPE and RMSE for a forecast series."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) != len(predicted):
        raise ForecastError("Actual and predicted series must have the same length")

    epsilon = 1e-6
    mape = np.mean(np.abs((actual - predicted) / np.maximum(np.abs(actual), epsilon))) * 100.0
    wape = np.sum(np.abs(actual - predicted)) / max(np.sum(np.abs(actual)), epsilon) * 100.0
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    return {"mape": float(mape), "wape": float(wape), "rmse": float(rmse)}


def rolling_backtest(weekly_df: pd.DataFrame, config: ForecastConfig | None = None) -> pd.DataFrame:
    """Run rolling-origin backtesting for each SKU without re-engineering features each split.

    Feature engineering is performed once up front and reused for every split,
    which substantially reduces CPU time and memory churn for long backtests.
    """

    config = config or ForecastConfig()
    records: list[dict[str, Any]] = []

    feature_frame = add_forecast_features(weekly_df, config)
    feature_columns = [col for col in config.feature_columns if col in feature_frame.columns]
    missing = [col for col in config.feature_columns if col not in feature_frame.columns]
    if missing:
        raise ForecastError(f"Backtesting is missing required feature columns: {missing}")

    required_columns = list(
        dict.fromkeys(
            [
                "week_start",
                "sku_id",
                config.target_column,
                *feature_columns,
                "week_of_year",
                "promo_flag",
                "price_ratio",
                "inventory_coverage",
            ]
        )
    )

    for sku_id, sku_frame in feature_frame.groupby("sku_id", sort=True):
        logger.info("Rolling backtest: processing SKU %s", sku_id)
        history = sku_frame.sort_values("week_start").reset_index(drop=True)
        history = history[required_columns].dropna(subset=[config.target_column, *feature_columns]).copy()
        if len(history) < config.initial_train_weeks + config.horizon:
            logger.info("Skipping SKU %s because it does not have enough history", sku_id)
            continue

        for split_point in range(config.initial_train_weeks, len(history) - config.horizon + 1):
            train = history.iloc[:split_point]
            test = history.iloc[split_point : split_point + config.horizon]
            if len(train) < config.min_history_weeks:
                continue

            model, _ = _train_single_sku_model(train, config, ensure_features=False)
            predictions: list[float] = []
            cursor_history = train[config.target_column].to_numpy(dtype=float).tolist()

            for _, row in test.iterrows():
                lag_1 = cursor_history[-1] if len(cursor_history) >= 1 else 0.0
                lag_2 = cursor_history[-2] if len(cursor_history) >= 2 else 0.0
                lag_4 = cursor_history[-4] if len(cursor_history) >= 4 else 0.0
                lag_8 = cursor_history[-8] if len(cursor_history) >= 8 else 0.0
                feature_row = [
                    float(lag_1),
                    float(lag_2),
                    float(lag_4),
                    float(lag_8),
                    float(np.mean(cursor_history[-4:])) if len(cursor_history) >= 1 else 0.0,
                    float(np.mean(cursor_history[-8:])) if len(cursor_history) >= 1 else 0.0,
                    int(row.get("week_of_year", 1)),
                    int(row.get("promo_flag", 0)),
                    float(row.get("price_ratio", 1.0)),
                    float(row.get("inventory_coverage", 1.0)),
                ]

                if hasattr(model, "predict"):
                    prediction = float(model.predict(np.array([feature_row], dtype=float))[0])
                else:
                    prediction = float(model.predict(horizon=1)[0])

                prediction = max(prediction, 0.0)
                predictions.append(prediction)
                cursor_history.append(float(prediction))
                if len(cursor_history) > 100:
                    cursor_history = cursor_history[-100:]

            metrics = calculate_metrics(
                test[config.target_column].to_numpy(dtype=float),
                np.asarray(predictions, dtype=float),
            )
            records.append(
                {
                    "sku_id": str(sku_id),
                    "split_point": int(split_point),
                    "horizon": int(config.horizon),
                    **metrics,
                }
            )

    return pd.DataFrame(records)


def save_model_bundle(bundle: dict[str, Any], output_path: str | Path) -> Path:
    """Persist a model bundle to disk."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(bundle, handle)
    return path


def load_model_bundle(input_path: str | Path) -> dict[str, Any]:
    """Load a persisted model bundle from disk."""

    with Path(input_path).open("rb") as handle:
        return pickle.load(handle)


def save_visualization(bundle: dict[str, Any], output_path: str | Path) -> Path | None:
    """Create a simple forecast plot if matplotlib is available."""

    if plt is None:
        return None

    forecast_frame = generate_forecast_frame(bundle)
    if forecast_frame.empty:
        return None

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    sample = forecast_frame.head(12)
    ax.plot(range(len(sample)), sample["forecast_units"].to_numpy(), marker="o")
    ax.set_title("Forecasted weekly demand")
    ax.set_xlabel("Forecast step")
    ax.set_ylabel("Units")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def run_forecast_workflow(
    data_frame: pd.DataFrame | None = None,
    data_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    horizon: int = 4,
) -> dict[str, Any]:
    """Run the full forecasting workflow end to end and persist the artifacts."""

    config = ForecastConfig(horizon=horizon)
    project_root = _resolve_project_root()
    output_dir = Path(output_dir) if output_dir is not None else project_root / "data" / "processed" / "forecast"
    output_dir.mkdir(parents=True, exist_ok=True)

    if data_frame is None:
        frame = load_analysis_frame(data_path)
    else:
        frame = data_frame.copy()

    weekly_frame = build_weekly_dataset(frame)
    bundle = train_model_bundle(weekly_frame, config)
    forecast_frame = generate_forecast_frame(bundle, horizon=horizon, config=config)
    backtest_frame = rolling_backtest(weekly_frame, config)

    weekly_path = output_dir / "weekly_dataset.csv"
    forecast_path = output_dir / "forecast.csv"
    metrics_path = output_dir / "backtest_metrics.csv"
    bundle_path = output_dir / "forecast_bundle.pkl"
    plot_path = output_dir / "forecast_plot.png"

    weekly_frame.to_csv(weekly_path, index=False)
    forecast_frame.to_csv(forecast_path, index=False)
    backtest_frame.to_csv(metrics_path, index=False)
    save_model_bundle(bundle, bundle_path)
    save_visualization(bundle, plot_path)

    logger.info("Forecast workflow completed. Artifacts saved in %s", output_dir)
    return {
        "weekly_dataset": str(weekly_path),
        "forecast": str(forecast_path),
        "metrics": str(metrics_path),
        "model_bundle": str(bundle_path),
        "plot": str(plot_path) if plot_path.exists() else None,
        "forecast_rows": int(len(forecast_frame)),
        "backtest_rows": int(len(backtest_frame)),
    }


def load_latest_forecast_bundle(model_path: str | Path | None = None) -> dict[str, Any]:
    """Load the most recent persisted forecast bundle."""

    model_path = Path(model_path) if model_path is not None else _resolve_project_root() / "data" / "processed" / "forecast" / "forecast_bundle.pkl"
    if not model_path.exists():
        raise ForecastError(f"Forecast bundle not found at {model_path}")
    return load_model_bundle(model_path)


if __name__ == "__main__":
    run_forecast_workflow()
