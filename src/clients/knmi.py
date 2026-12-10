"""KNMI EDR 10-minute meteorological observations client and CoverageJSON parser."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from src.clients.http import get_with_retry
from src.config import KNMI_PARAMETERS, KNMI_STATION_MAP, KNMI_STATIONS, KnmiStationSpec

KNMI_EDR_COLLECTION_URL = (
    "https://api.dataplatform.knmi.nl/edr/v1/collections/"
    "10-minute-in-situ-meteorological-observations/locations"
)


class KnmiAxisValues(BaseModel):
    model_config = ConfigDict(extra="allow")

    values: list[Any]


class KnmiAxes(BaseModel):
    model_config = ConfigDict(extra="allow")

    x: KnmiAxisValues
    y: KnmiAxisValues
    t: KnmiAxisValues


class KnmiDomain(BaseModel):
    model_config = ConfigDict(extra="allow")

    axes: KnmiAxes


class KnmiRangeValues(BaseModel):
    model_config = ConfigDict(extra="allow")

    values: list[float | int | None]


class KnmiCoverage(BaseModel):
    """Single station Coverage block from KNMI EDR CoverageJSON."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    location_id: str = Field(alias="eumetnet:locationId")
    domain: KnmiDomain
    ranges: dict[str, KnmiRangeValues] = Field(default_factory=dict)


class KnmiEnvelope(BaseModel):
    """Top-level CoverageCollection returned by KNMI EDR."""

    model_config = ConfigDict(extra="allow")

    type: str = "CoverageCollection"
    coverages: list[KnmiCoverage] = Field(default_factory=list)


_COVERAGE_LIST_ADAPTER = TypeAdapter(list[KnmiCoverage])


def compute_knmi_datetime_interval(start_utc: datetime, end_utc: datetime) -> str:
    """Build KNMI EDR datetime interval shifted by +10m because -PT10M is end-of-interval.

    For UTC day [00:00, next_day 00:00), requesting 00:10:00Z/next_dayT00:00:00Z returns the
    144 intervals whose validfrom_utc spans [00:00, 23:50].
    """
    if start_utc.tzinfo is None:
        start_utc = start_utc.replace(tzinfo=UTC)
    if end_utc.tzinfo is None:
        end_utc = end_utc.replace(tzinfo=UTC)

    query_start = (start_utc + timedelta(minutes=10)).astimezone(UTC)
    query_end = end_utc.astimezone(UTC)
    start_str = query_start.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_str = query_end.strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{start_str}/{end_str}"


def parse_knmi_payload(payload: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate KNMI CoverageCollection (or list of coverages) and flatten to raw Bronze rows."""
    if isinstance(payload, list):
        coverages = _COVERAGE_LIST_ADAPTER.validate_python(payload)
    else:
        coverages = KnmiEnvelope.model_validate(payload).coverages

    rows: list[dict[str, Any]] = []
    for cov in coverages:
        timestamps = cov.domain.axes.t.values
        lon = float(cov.domain.axes.x.values[0])
        lat = float(cov.domain.axes.y.values[0])
        station_id = cov.location_id
        spec = KNMI_STATION_MAP.get(station_id)

        ff_vals = cov.ranges["ff"].values if "ff" in cov.ranges else [None] * len(timestamps)
        qg_vals = cov.ranges["qg"].values if "qg" in cov.ranges else [None] * len(timestamps)
        ta_vals = cov.ranges["ta"].values if "ta" in cov.ranges else [None] * len(timestamps)

        if not (len(timestamps) == len(ff_vals) == len(qg_vals) == len(ta_vals)):
            raise ValueError(
                f"Length mismatch in KNMI coverage for {station_id}: "
                f"t={len(timestamps)}, ff={len(ff_vals)}, qg={len(qg_vals)}, ta={len(ta_vals)}"
            )

        has_ff = any(v is not None for v in ff_vals)
        has_qg = any(v is not None for v in qg_vals)
        has_ta = any(v is not None for v in ta_vals)

        for ts, ff, qg, ta in zip(timestamps, ff_vals, qg_vals, ta_vals, strict=True):
            rows.append(
                {
                    "station_id": station_id,
                    "station_name": spec.name if spec else None,
                    "is_coastal": spec.is_coastal if spec else None,
                    "lon": lon,
                    "lat": lat,
                    "timestamp_utc": str(ts),
                    "ff": None if ff is None else float(ff),
                    "qg": None if qg is None else float(qg),
                    "ta": None if ta is None else float(ta),
                    "has_wind_sensor": spec.has_wind_sensor if spec else has_ff,
                    "has_solar_sensor": spec.has_solar_sensor if spec else has_qg,
                    "has_temp_sensor": spec.has_temp_sensor if spec else has_ta,
                }
            )

    return rows


class KnmiClient:
    """Resilient KNMI EDR 10-minute observation client."""

    def __init__(self, api_key: str, timeout: float = 30.0) -> None:
        if not api_key:
            raise ValueError("KNMI_API_KEY is required.")
        self.headers = {"Authorization": api_key}
        self.timeout = timeout

    def fetch_observations(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        stations: Sequence[KnmiStationSpec | str] = KNMI_STATIONS,
        parameters: Sequence[str] = KNMI_PARAMETERS,
        chunk_days: int = 14,
        request_delay: float = 0.15,
        client: httpx.Client | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch raw 10-minute observations across stations in chunked UTC windows."""
        if start_utc.tzinfo is None:
            start_utc = start_utc.replace(tzinfo=UTC)
        if end_utc.tzinfo is None:
            end_utc = end_utc.replace(tzinfo=UTC)
        if start_utc >= end_utc:
            raise ValueError("start_utc must be strictly before end_utc.")

        station_ids = [
            s.station_id if isinstance(s, KnmiStationSpec) else s for s in stations
        ]
        param_str = ",".join(parameters)
        all_rows: list[dict[str, Any]] = []

        own_client = client is None
        http_client = client or httpx.Client(timeout=self.timeout)

        try:
            cursor = start_utc
            first_req = True
            while cursor < end_utc:
                chunk_end = min(cursor + timedelta(days=chunk_days), end_utc)
                dt_interval = compute_knmi_datetime_interval(cursor, chunk_end)

                for stn_id in station_ids:
                    if not first_req and request_delay > 0:
                        time.sleep(request_delay)
                    first_req = False
                    url = f"{KNMI_EDR_COLLECTION_URL}/{stn_id}"
                    resp = get_with_retry(
                        http_client,
                        url,
                        headers=self.headers,
                        params={"datetime": dt_interval, "parameter-name": param_str},
                    )
                    all_rows.extend(parse_knmi_payload(resp.json()))

                cursor = chunk_end
        finally:
            if own_client:
                http_client.close()

        return all_rows
