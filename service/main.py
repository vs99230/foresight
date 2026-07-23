"""FastAPI service for the FORESIGHT forecasting and inventory-risk workflow."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.forecast import run_forecast_workflow
from src.risk import run_risk_workflow

logger = logging.getLogger("foresight.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

app = FastAPI(
    title="FORESIGHT API",
    version="1.0.0",
    description="Forecasting and inventory-risk endpoints for the FORESIGHT platform.",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=[
        {"name": "Health", "description": "Service health and metadata endpoints."},
        {"name": "Forecast", "description": "Forecast generation and forecast sample retrieval."},
        {"name": "Risk", "description": "Inventory risk analysis and report export."},
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ErrorResponse(BaseModel):
    """Standard error payload returned by the API."""

    model_config = ConfigDict(extra="forbid")

    success: bool = False
    error: str
    detail: str | None = None


class RootResponse(BaseModel):
    """Response payload for the API root endpoint."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(default="ok", description="API status")
    service: str = Field(default="foresight-api", description="Service name")
    version: str = Field(default="1.0.0", description="API version")
    docs_url: str = Field(default="/docs", description="Swagger documentation URL")


class HealthResponse(BaseModel):
    """Health-check payload returned by the service."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(default="ok", description="Service health state")
    service: str = Field(default="foresight-api", description="API service name")


class ForecastRequest(BaseModel):
    """Request model for running the forecast workflow."""

    model_config = ConfigDict(extra="forbid")

    horizon: int = Field(default=4, ge=1, le=12, description="Number of weeks to forecast")
    output_dir: str | None = Field(default=None, description="Optional output directory for forecast artifacts")

    @field_validator("output_dir")
    @classmethod
    def validate_output_dir(cls, value: str | None) -> str | None:
        if value is None:
            return value
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("output_dir cannot be empty")
        return cleaned


class ForecastResponse(BaseModel):
    """Response model for the forecast workflow."""

    model_config = ConfigDict(extra="forbid")

    weekly_dataset: str
    forecast: str
    metrics: str
    model_bundle: str
    plot: str | None = None
    forecast_rows: int
    backtest_rows: int


class RiskRequest(BaseModel):
    """Request model for running the risk analysis workflow."""

    model_config = ConfigDict(extra="forbid")

    output_dir: str | None = Field(default=None, description="Optional output directory for risk artifacts")

    @field_validator("output_dir")
    @classmethod
    def validate_output_dir(cls, value: str | None) -> str | None:
        if value is None:
            return value
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("output_dir cannot be empty")
        return cleaned


class RiskResponse(BaseModel):
    """Response model for the risk workflow."""

    model_config = ConfigDict(extra="forbid")

    rows: int
    csv_path: str
    json_path: str


def _clean_output_dir(output_dir: str | None) -> str | None:
    """Validate and normalize an optional output directory string."""
    if output_dir is None:
        return None
    cleaned = output_dir.strip()
    if not cleaned:
        raise ValueError("output_dir cannot be empty")
    return cleaned


def _ensure_forecast_artifacts(output_dir: str | None, horizon: int) -> Path:
    """Ensure forecast artifacts exist and return the output directory."""
    target_dir = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "data" / "processed" / "forecast"
    target_dir.mkdir(parents=True, exist_ok=True)
    forecast_csv = target_dir / "forecast.csv"
    if not forecast_csv.exists():
        run_forecast_workflow(output_dir=target_dir, horizon=horizon)
    return target_dir


def _ensure_risk_artifacts(output_dir: str | None) -> Path:
    """Ensure risk artifacts exist and return the report directory."""
    target_dir = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "reports"
    target_dir.mkdir(parents=True, exist_ok=True)
    risk_csv = target_dir / "inventory_risk.csv"
    if not risk_csv.exists():
        run_risk_workflow(output_dir=target_dir)
    return target_dir


@app.middleware("http")
async def log_requests(request: Request, call_next: Any) -> Any:
    """Log request method, endpoint, and latency for observability."""
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info("%s %s completed in %.2f ms with status %s", request.method, request.url.path, elapsed_ms, response.status_code)
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Return a consistent JSON error payload for HTTP exceptions."""
    logger.warning("HTTP %s for %s: %s", exc.status_code, request.url.path, exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(success=False, error=str(exc.detail), detail=None).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return a consistent JSON error payload for request validation errors."""
    logger.warning("Validation error for %s: %s", request.url.path, exc.errors())
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(success=False, error="Request validation failed", detail=str(exc.errors())).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a safe JSON payload for unexpected server errors."""
    logger.exception("Unhandled exception for %s", request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(success=False, error="Internal server error", detail=str(exc)).model_dump(),
    )


@app.get("/", response_model=RootResponse, tags=["Health"], summary="API root")
def root() -> RootResponse:
    """Return basic API metadata for the service root."""
    return RootResponse(
        status="ok",
        service="foresight-api",
        version="1.0.0",
        docs_url="/docs",
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"], summary="Health check")
def health_check() -> HealthResponse:
    """Return a simple health-check payload for the API."""
    return HealthResponse()


@app.post(
    "/forecast",
    response_model=ForecastResponse,
    status_code=status.HTTP_200_OK,
    tags=["Forecast"],
    summary="Run the forecast workflow",
    description="Generate forecasting artifacts and return their output paths.",
)
def run_forecast(payload: ForecastRequest) -> ForecastResponse:
    """Run the forecasting workflow and return artifact paths."""
    try:
        cleaned_output_dir = _clean_output_dir(payload.output_dir)
        result = run_forecast_workflow(output_dir=cleaned_output_dir, horizon=payload.horizon)
        return ForecastResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - API safety
        logger.exception("Forecast workflow failed")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@app.post(
    "/risk",
    response_model=RiskResponse,
    status_code=status.HTTP_200_OK,
    tags=["Risk"],
    summary="Run the inventory risk workflow",
    description="Generate inventory risk artifacts and return their output paths.",
)
def run_risk(payload: RiskRequest) -> RiskResponse:
    """Run the inventory-risk workflow and return artifact paths."""
    try:
        cleaned_output_dir = _clean_output_dir(payload.output_dir)
        _, csv_path, json_path = run_risk_workflow(output_dir=cleaned_output_dir)
        risk_frame = pd.read_csv(csv_path) if Path(csv_path).exists() else pd.DataFrame()
        return RiskResponse(rows=int(len(risk_frame)), csv_path=str(csv_path), json_path=str(json_path))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - API safety
        logger.exception("Risk workflow failed")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@app.get(
    "/forecast/sample",
    response_model=list[dict[str, Any]],
    tags=["Forecast"],
    summary="Get forecast sample",
    description="Return a small sample of the latest forecast data when available.",
)
def sample_forecast() -> list[dict[str, Any]]:
    """Return a small sample of the latest forecast data when available."""
    try:
        forecast_dir = _ensure_forecast_artifacts(None, horizon=4)
        forecast_path = forecast_dir / "forecast.csv"
        if not forecast_path.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Forecast data not found")

        frame = pd.read_csv(forecast_path)
        return frame.head(10).to_dict(orient="records")
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - API safety
        logger.exception("Forecast sample retrieval failed")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("service.main:app", host="127.0.0.1", port=8000, reload=True)
