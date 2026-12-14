"""Offline unit tests for FastAPI app, live alignment, and 15-minute cache protection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app as api_module
from src.api.live_inference import LiveGridForecaster, align_raw_to_gold_15m


def _mock_raw_api_rows(n_days: int = 8) -> tuple[list[dict], list[dict], list[dict]]:
    """Build realistic raw TenneT, NED.nl, and KNMI payloads spanning 8 days + 4h forecast."""
    start = pd.Timestamp("2026-12-01 00:00:00+00:00")
    ts_15 = pd.date_range(start, periods=n_days * 96, freq="15min", tz="UTC")
    ts_15_local = ts_15.tz_convert("Europe/Amsterdam")

    tennet_rows: list[dict[str, Any]] = []
    for t_loc in ts_15_local:
        isp = t_loc.hour * 4 + t_loc.minute // 15 + 1
        surplus = -25.0 if 11 <= t_loc.hour <= 14 else 95.0
        tennet_rows.append(
            {
                "time_interval_start_local": t_loc.strftime("%Y-%m-%dT%H:%M"),
                "time_interval_end_local": (t_loc + pd.Timedelta(minutes=15)).strftime(
                    "%Y-%m-%dT%H:%M"
                ),
                "isp": str(isp),
                "shortage": str(surplus + 10.0),
                "surplus": str(surplus),
                "dispatch_up": str(surplus + 10.0),
                "dispatch_down": str(surplus),
                "regulation_state": -1 if surplus < 0 else 1,
            }
        )

    # Extend NED forecasts 4 hours beyond TenneT settled range
    ts_10_ned = pd.date_range(start, periods=n_days * 144 + 24, freq="10min", tz="UTC")
    ts_15_ned = pd.date_range(start, periods=n_days * 96 + 16, freq="15min", tz="UTC")
    ned_rows: list[dict[str, Any]] = []
    for t in ts_10_ned:
        iso = t.isoformat()
        for tid, cap in [(1, 2_000_000.0), (2, 3_500_000.0), (17, 2_500_000.0)]:
            for cid in (1, 2):
                ned_rows.append(
                    {
                        "type_uri": f"/v1/types/{tid}",
                        "classification_uri": f"/v1/classifications/{cid}",
                        "validfrom": iso,
                        "lastupdate": iso,
                        "capacity": cap,
                    }
                )
    for t in ts_15_ned:
        iso = t.isoformat()
        for cid in (1, 2):
            ned_rows.append(
                {
                    "type_uri": "/v1/types/18",
                    "classification_uri": f"/v1/classifications/{cid}",
                    "validfrom": iso,
                    "lastupdate": iso,
                    "capacity": 3_000_000.0,
                }
            )

    ts_10_knmi = pd.date_range(
        start + pd.Timedelta(minutes=10), periods=n_days * 144, freq="10min", tz="UTC"
    )
    knmi_rows: list[dict[str, Any]] = []
    for t in ts_10_knmi:
        iso = t.strftime("%Y-%m-%dT%H:%M:%SZ")
        knmi_rows.append(
            {
                "station_id": "0-20000-0-06215",
                "is_coastal": True,
                "timestamp_utc": iso,
                "ff": 8.5,
                "qg": 240.0,
                "ta": 11.2,
            }
        )
        knmi_rows.append(
            {
                "station_id": "0-20000-0-06260",
                "is_coastal": False,
                "timestamp_utc": iso,
                "ff": 5.0,
                "qg": 220.0,
                "ta": 10.4,
            }
        )

    return tennet_rows, ned_rows, knmi_rows


def test_align_raw_to_gold_15m_shapes_and_forecasts() -> None:
    t_rows, n_rows, k_rows = _mock_raw_api_rows(n_days=8)
    gold, latest = align_raw_to_gold_15m(t_rows, n_rows, k_rows, future_hours=4)

    assert len(gold) == 8 * 96 + 16
    assert latest == pd.Timestamp("2026-12-08 23:45:00+00:00")
    assert np.isclose(gold["coastal_wind_speed_ms"].dropna().iloc[-1], 8.5)
    assert np.isclose(gold["solar_forecast_mw"].iloc[-1], 3500.0)


def test_fastapi_health_dashboard_manual_and_cached_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t_rows, n_rows, k_rows = _mock_raw_api_rows(n_days=8)
    call_counter = {"tennet": 0}

    class DummySettings:
        tennet_api_key = "dummy"
        ned_api_key = "dummy"
        knmi_api_key = "dummy"

    def fake_tennet(self: Any, s: Any, e: Any, **kw: Any) -> list[dict]:
        call_counter["tennet"] += 1
        return t_rows

    monkeypatch.setattr("src.api.live_inference.TennetClient.fetch_settlement_prices", fake_tennet)
    monkeypatch.setattr(
        "src.api.live_inference.NedClient.fetch_utilizations", lambda self, s, e, **kw: n_rows
    )
    monkeypatch.setattr(
        "src.api.live_inference.KnmiClient.fetch_observations", lambda self, s, e, **kw: k_rows
    )

    forecaster = LiveGridForecaster(
        models_dir="models", cache_ttl_seconds=900, settings=DummySettings()  # type: ignore[arg-type]
    )
    monkeypatch.setattr(api_module, "_forecaster", forecaster)

    with TestClient(api_module.app) as client:
        # 1. Health endpoint
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["models"]["1h"]["bess_threshold"] == 0.62
        assert body["models"]["3h"]["bess_threshold"] == 0.65

        # 2. Root HTML dashboard
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "NL Grid Negative-Price" in r_home.text

        # 3. Manual inference endpoint
        r_man = client.post(
            "/predict/manual",
            json={"horizon": "1h", "features": {"surplus_price_lag1": -50.0, "y_neg_lag1": 1.0}},
        )
        assert r_man.status_code == 200
        m_json = r_man.json()
        assert 0.0 <= m_json["prob_neg_surplus"] <= 1.0
        assert m_json["bess_action"] in ("CHARGE", "HOLD")

        # 4. Live endpoint + verify 15-minute cache blocks duplicate TenneT calls
        r_live1 = client.get("/predict/live")
        assert r_live1.status_code == 200
        j1 = r_live1.json()
        assert j1["cached"] is False
        assert call_counter["tennet"] == 1
        assert 0.0 <= j1["horizon_1h"]["prob_neg_surplus"] <= 1.0
        assert 0.0 <= j1["horizon_3h"]["prob_neg_surplus"] <= 1.0

        r_live2 = client.get("/predict/live")
        assert r_live2.status_code == 200
        j2 = r_live2.json()
        assert j2["cached"] is True
        assert call_counter["tennet"] == 1
