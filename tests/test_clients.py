"""Offline unit tests for TenneT, NED.nl, KNMI EDR clients, and retry behavior."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from src.clients.http import get_with_retry
from src.clients.knmi import compute_knmi_datetime_interval, parse_knmi_payload
from src.clients.ned import NedClient, parse_ned_payload
from src.clients.tennet import compute_tennet_local_window, parse_tennet_payload

SAMPLES_DIR = Path("data/samples")
SLICES_DIR = SAMPLES_DIR / "eda_slices"


def test_tennet_sample_and_dst_fallback() -> None:
    sample_payload = json.loads((SAMPLES_DIR / "tennet_sample.json").read_text(encoding="utf-8"))
    rows_sample = parse_tennet_payload(sample_payload)
    assert len(rows_sample) == 95
    assert rows_sample[0]["isp"] == "1"
    assert rows_sample[0]["currency"] == "EUR"

    dst_payload = json.loads(
        (SLICES_DIR / "tennet_dst_fallback.json").read_text(encoding="utf-8")
    )
    rows_dst = parse_tennet_payload(dst_payload)
    oct25_rows = [r for r in rows_dst if r["time_interval_start_local"].startswith("2026-10-25")]
    assert len(oct25_rows) == 100
    assert {int(r["isp"]) for r in oct25_rows} == set(range(1, 101))

    # Structural NULLs must be preserved as None, never coerced to "0"
    assert any(r["dispatch_up"] is None for r in oct25_rows)
    assert any(r["dispatch_down"] is None for r in oct25_rows)


def test_tennet_flattens_all_timeseries_blocks() -> None:
    payload = {
        "Response": {
            "TimeSeries": [
                {
                    "mRID": 1,
                    "Period": {
                        "Points": [
                            {
                                "timeInterval_start": "2026-12-01T00:00",
                                "timeInterval_end": "2026-12-01T00:15",
                                "isp": "1",
                                "shortage": "100.00",
                                "surplus": "90.00",
                                "regulation_state": 1,
                            }
                        ]
                    },
                },
                {
                    "mRID": 2,
                    "Period": {
                        "Points": [
                            {
                                "timeInterval_start": "2026-12-02T00:00",
                                "timeInterval_end": "2026-12-02T00:15",
                                "isp": "1",
                                "shortage": "110.00",
                                "surplus": "95.00",
                                "regulation_state": -1,
                            }
                        ]
                    },
                },
            ]
        }
    }
    rows = parse_tennet_payload(payload)
    assert [r["mrid"] for r in rows] == ["1", "2"]


def test_tennet_rejects_malformed_envelope() -> None:
    with pytest.raises(ValidationError):
        parse_tennet_payload({"unexpected": {}})


def test_tennet_local_window_pads_full_days() -> None:
    start_utc = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    end_utc = datetime(2026, 12, 2, 0, 0, tzinfo=UTC)
    date_from, date_to = compute_tennet_local_window(start_utc, end_utc)
    assert date_from == "01-12-2026 00:00:00"
    assert date_to == "02-12-2026 03:00:00"


def test_ned_sample_and_multiday_slice() -> None:
    sample_payload = json.loads((SAMPLES_DIR / "ned_sample.json").read_text(encoding="utf-8"))
    rows_sample = parse_ned_payload(sample_payload)
    assert len(rows_sample) == 144
    assert rows_sample[0]["type_uri"] == "/v1/types/2"
    assert rows_sample[0]["validfrom"].endswith("+00:00")

    multiday_payload = json.loads(
        (SLICES_DIR / "ned_multiday_dec.json").read_text(encoding="utf-8")
    )
    rows_multi = parse_ned_payload(multiday_payload)
    assert len(rows_multi) == 2592


def test_ned_follows_hydra_pagination_and_uses_15m_for_fossil_gas() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if "page=2" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "hydra:member": [
                        {
                            "id": 2,
                            "point": "/v1/points/0",
                            "type": "/v1/types/18",
                            "granularity": "/v1/granularities/4",
                            "granularitytimezone": "/v1/granularity_time_zones/0",
                            "activity": "/v1/activities/1",
                            "classification": "/v1/classifications/2",
                            "capacity": 1000,
                            "volume": 250,
                            "percentage": 0.5,
                            "emission": 100,
                            "emissionfactor": 400,
                            "validfrom": "2026-12-01T00:15:00+00:00",
                            "validto": "2026-12-01T00:30:00+00:00",
                            "lastupdate": "2026-12-02T00:00:00+00:00",
                        }
                    ],
                    "hydra:view": {},
                },
            )
        return httpx.Response(
            200,
            json={
                "hydra:member": [
                    {
                        "id": 1,
                        "point": "/v1/points/0",
                        "type": "/v1/types/18",
                        "granularity": "/v1/granularities/4",
                        "granularitytimezone": "/v1/granularity_time_zones/0",
                        "activity": "/v1/activities/1",
                        "classification": "/v1/classifications/2",
                        "capacity": 1000,
                        "volume": 250,
                        "percentage": 0.5,
                        "emission": 100,
                        "emissionfactor": 400,
                        "validfrom": "2026-12-01T00:00:00+00:00",
                        "validto": "2026-12-01T00:15:00+00:00",
                        "lastupdate": "2026-12-02T00:00:00+00:00",
                    }
                ],
                "hydra:view": {"hydra:next": "/v1/utilizations?page=2"},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ned = NedClient(api_key="test-key")
    rows = ned.fetch_utilizations(
        datetime(2026, 12, 1, tzinfo=UTC),
        datetime(2026, 12, 2, tzinfo=UTC),
        request_delay=0.0,
        client=client,
    )
    # 4 series x 2 classifications x 2 pages = 16 rows
    assert len(rows) == 16
    assert any("type=18" in u and "granularity=4" in u for u in requested_urls)
    assert any("type=2" in u and "granularity=3" in u for u in requested_urls)
    assert any(u.endswith("/v1/utilizations?page=2") for u in requested_urls)


def test_knmi_sample_and_ijmuiden_sensor_flags() -> None:
    sample_payload = json.loads((SAMPLES_DIR / "knmi_sample.json").read_text(encoding="utf-8"))
    rows_sample = parse_knmi_payload(sample_payload)
    assert len(rows_sample) == 144
    assert rows_sample[0]["station_id"] == "0-20000-0-06260"
    assert rows_sample[0]["has_solar_sensor"] is True

    dst_payload = json.loads((SLICES_DIR / "knmi_dst_fallback.json").read_text(encoding="utf-8"))
    rows_dst = parse_knmi_payload(dst_payload)
    assert len(rows_dst) == 720

    ijmuiden_rows = [r for r in rows_dst if r["station_id"] == "0-20000-0-06225"]
    assert len(ijmuiden_rows) == 144
    assert all(r["has_wind_sensor"] is True for r in ijmuiden_rows)
    assert all(r["has_solar_sensor"] is False for r in ijmuiden_rows)
    assert all(r["has_temp_sensor"] is False for r in ijmuiden_rows)
    assert all(r["qg"] is None and r["ta"] is None for r in ijmuiden_rows)
    assert all(r["ff"] is not None for r in ijmuiden_rows)


def test_knmi_datetime_interval_shifts_by_10m() -> None:
    interval = compute_knmi_datetime_interval(
        datetime(2026, 12, 1, 0, 0, tzinfo=UTC),
        datetime(2026, 12, 2, 0, 0, tzinfo=UTC),
    )
    assert interval == "2026-12-01T00:10:00Z/2026-12-02T00:00:00Z"


def test_http_retry_handles_429_and_503(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        if attempts == 2:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        resp = get_with_retry(client, "https://example.test/api")

    assert attempts == 3
    assert resp.json() == {"ok": True}
