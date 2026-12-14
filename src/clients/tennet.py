"""TenneT Settlement Prices API client and raw Bronze payload parser."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.clients.http import get_with_retry

TENNET_SETTLEMENT_URL = "https://api.tennet.eu/publications/v1/settlement-prices"
AMSTERDAM_TZ = ZoneInfo("Europe/Amsterdam")


class TennetPointRaw(BaseModel):
    """Raw 15-minute ISP settlement price point as returned by TenneT."""

    model_config = ConfigDict(extra="allow")

    timeInterval_start: str
    timeInterval_end: str
    isp: str | int
    incident_reserve_up: str | None = None
    incident_reserve_down: str | None = None
    dispatch_up: str | float | int | None = None
    dispatch_down: str | float | int | None = None
    shortage: str | float | int | None = None
    surplus: str | float | int | None = None
    regulation_state: int | str
    regulating_condition: str | None = None


class TennetPeriodRaw(BaseModel):
    model_config = ConfigDict(extra="allow")

    Points: list[TennetPointRaw] = Field(default_factory=list)


class TennetTimeSeriesRaw(BaseModel):
    model_config = ConfigDict(extra="allow")

    mRID: int | str | None = None
    price_Measurement_Unit_name: str | None = None
    currency_Unit_name: str | None = None
    Period: TennetPeriodRaw


class TennetResponseBody(BaseModel):
    model_config = ConfigDict(extra="allow")

    informationType: str | None = None
    TimeSeries: list[TennetTimeSeriesRaw] = Field(default_factory=list)


class TennetEnvelope(BaseModel):
    """Top-level TenneT settlement-prices API envelope."""

    model_config = ConfigDict(extra="allow")

    Response: TennetResponseBody


def compute_tennet_local_window(start_utc: datetime, end_utc: datetime) -> tuple[str, str]:
    """Convert a UTC [start, end) range into TenneT's Europe/Amsterdam dd-mm-YYYY HH:MM:SS bounds.

    Pads to the start of the starting Amsterdam local day and +2h past end_utc in Amsterdam
    local time so ISP 96 (and 100 on DST fall-back) is never truncated at day boundaries.
    """
    if start_utc.tzinfo is None:
        start_utc = start_utc.replace(tzinfo=UTC)
    if end_utc.tzinfo is None:
        end_utc = end_utc.replace(tzinfo=UTC)

    start_local = start_utc.astimezone(AMSTERDAM_TZ)
    end_local = end_utc.astimezone(AMSTERDAM_TZ)

    from_dt = start_local.replace(hour=0, minute=0, second=0, microsecond=0)
    to_dt = (end_local + timedelta(hours=2)).replace(minute=0, second=0, microsecond=0)

    return from_dt.strftime("%d-%m-%Y %H:%M:%S"), to_dt.strftime("%d-%m-%Y %H:%M:%S")


def parse_tennet_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate a TenneT JSON payload and flatten all Response.TimeSeries[] points for Bronze."""
    envelope = TennetEnvelope.model_validate(payload)
    rows: list[dict[str, Any]] = []

    for ts in envelope.Response.TimeSeries:
        mrid = str(ts.mRID) if ts.mRID is not None else None
        unit = ts.price_Measurement_Unit_name
        currency = ts.currency_Unit_name

        for pt in ts.Period.Points:
            rows.append(
                {
                    "time_interval_start_local": pt.timeInterval_start,
                    "time_interval_end_local": pt.timeInterval_end,
                    "isp": str(pt.isp),
                    "incident_reserve_up": pt.incident_reserve_up,
                    "incident_reserve_down": pt.incident_reserve_down,
                    "dispatch_up": None if pt.dispatch_up is None else str(pt.dispatch_up),
                    "dispatch_down": None if pt.dispatch_down is None else str(pt.dispatch_down),
                    "shortage": None if pt.shortage is None else str(pt.shortage),
                    "surplus": None if pt.surplus is None else str(pt.surplus),
                    "regulation_state": int(pt.regulation_state),
                    "regulating_condition": pt.regulating_condition,
                    "mrid": mrid,
                    "price_unit": unit,
                    "currency": currency,
                }
            )

    return rows


class TennetClient:
    """Resilient TenneT settlement-prices client."""

    def __init__(self, api_key: str, timeout: float = 30.0) -> None:
        if not api_key:
            raise ValueError("TENNET_API_KEY is required.")
        self.headers = {"apikey": api_key, "Accept": "application/json"}
        self.timeout = timeout

    def fetch_settlement_prices(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        chunk_days: int = 25,
        request_delay: float = 13.0,
        client: httpx.Client | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch raw settlement price points covering [start_utc, end_utc) in chunked requests."""
        if start_utc >= end_utc:
            raise ValueError("start_utc must be strictly before end_utc.")

        all_rows: list[dict[str, Any]] = []
        own_client = client is None
        http_client = client or httpx.Client(timeout=self.timeout)

        try:
            cursor = start_utc
            first_chunk = True
            while cursor < end_utc:
                if not first_chunk and request_delay > 0:
                    time.sleep(request_delay)
                first_chunk = False
                chunk_end = min(cursor + timedelta(days=chunk_days), end_utc)
                date_from, date_to = compute_tennet_local_window(cursor, chunk_end)
                resp = get_with_retry(
                    http_client,
                    TENNET_SETTLEMENT_URL,
                    headers=self.headers,
                    params={"date_from": date_from, "date_to": date_to},
                )
                all_rows.extend(parse_tennet_payload(resp.json()))
                cursor = chunk_end
        finally:
            if own_client:
                http_client.close()

        return all_rows
