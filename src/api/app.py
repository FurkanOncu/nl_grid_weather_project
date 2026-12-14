"""FastAPI application serving live Dutch electricity negative-price forecasts."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.api.live_inference import LiveGridForecaster

_forecaster: LiveGridForecaster | None = None
_DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


def get_forecaster() -> LiveGridForecaster:
    global _forecaster
    if _forecaster is None:
        _forecaster = LiveGridForecaster()
    return _forecaster


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_forecaster()
    yield


app = FastAPI(
    title="NL Grid Negative-Price & BESS Forecaster",
    description=(
        "Live 1h (100% live-clean Exp B) and 3h (+ live NED forecasts Exp C) probabilistic "
        "forecasting API for Dutch TenneT negative imbalance surplus prices."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class ManualPredictRequest(BaseModel):
    """Payload for manual feature inference without calling external APIs."""

    horizon: Literal["1h", "3h"] = Field(
        default="1h", description="Forecast horizon: '1h' (Exp B) or '3h' (Exp C)."
    )
    features: dict[str, float] = Field(
        default_factory=lambda: {
            "surplus_price_lag1": -45.0,
            "surplus_roll_min_1h": -60.0,
            "surplus_roll_min_4h": -80.0,
            "y_neg_lag1": 1.0,
            "neg_rate_roll_24h": 0.25,
            "coastal_wind_lag1": 9.5,
            "inland_wind_lag1": 5.0,
            "solar_irr_diff_1h": 140.0,
            "target_is_weekend": 1.0,
        },
        description="Subset or full dict of model feature values (omitted fields default to NaN).",
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root_dashboard() -> str:
    return _DASHBOARD_PATH.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, Any]:
    return get_forecaster().health_info()


@app.get("/predict/live")
def predict_live(
    refresh: bool = Query(
        default=False,
        description="Bypass the 15-minute cache (use sparingly: TenneT limit is 25 calls/day).",
    ),
) -> dict[str, Any]:
    try:
        return get_forecaster().predict_live(force_refresh=refresh)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Live inference failed: {exc}") from exc


@app.post("/predict/manual")
def predict_manual(req: ManualPredictRequest) -> dict[str, Any]:
    try:
        return get_forecaster().predict_manual(horizon=req.horizon, features=req.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
