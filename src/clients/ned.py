"""NED.nl Utilization API client with Hydra pagination and Pydantic envelope validation."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from src.clients.http import get_with_retry
from src.config import (
    NED_ACTIVITY_PROVIDING,
    NED_CLASSIFICATIONS,
    NED_POINT_NL,
    NED_SERIES,
    NED_TZ_UTC,
    NedSeriesSpec,
)

NED_BASE_URL = "https://api.ned.nl"
NED_UTILIZATIONS_URL = f"{NED_BASE_URL}/v1/utilizations"


class NedMemberRaw(BaseModel):
    """Single utilization record from NED.nl JSON-LD response."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: int
    point: str
    type: str
    granularity: str
    granularitytimezone: str
    activity: str
    classification: str
    capacity: int | float | None = None
    volume: int | float | None = None
    percentage: int | float | None = None
    emission: int | float | None = None
    emissionfactor: int | float | None = None
    validfrom: str
    validto: str
    lastupdate: str


class NedHydraView(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    next_link: str | None = Field(default=None, alias="hydra:next")


class NedHydraEnvelope(BaseModel):
    """Hydra collection envelope returned by /v1/utilizations."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    members: list[NedMemberRaw] = Field(default_factory=list, alias="hydra:member")
    view: NedHydraView | None = Field(default=None, alias="hydra:view")


_MEMBER_LIST_ADAPTER = TypeAdapter(list[NedMemberRaw])


def _member_to_bronze_dict(member: NedMemberRaw) -> dict[str, Any]:
    return {
        "ned_id": member.id,
        "point_uri": member.point,
        "type_uri": member.type,
        "granularity_uri": member.granularity,
        "granularity_tz_uri": member.granularitytimezone,
        "activity_uri": member.activity,
        "classification_uri": member.classification,
        "capacity": member.capacity,
        "volume": member.volume,
        "percentage": member.percentage,
        "emission": member.emission,
        "emissionfactor": member.emissionfactor,
        "validfrom": member.validfrom,
        "validto": member.validto,
        "lastupdate": member.lastupdate,
    }


def parse_ned_payload(payload: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate a NED Hydra envelope or list of member dicts into raw Bronze rows."""
    if isinstance(payload, list):
        members = _MEMBER_LIST_ADAPTER.validate_python(payload)
    else:
        envelope = NedHydraEnvelope.model_validate(payload)
        members = envelope.members

    return [_member_to_bronze_dict(m) for m in members]


class NedClient:
    """Resilient NED.nl utilization client supporting Hydra pagination and multi-granularity."""

    def __init__(self, api_key: str, timeout: float = 30.0) -> None:
        if not api_key:
            raise ValueError("NED_API_KEY is required.")
        self.headers = {"X-AUTH-TOKEN": api_key, "Accept": "application/ld+json"}
        self.timeout = timeout

    def fetch_paginated(
        self,
        params: dict[str, str | int],
        *,
        client: httpx.Client | None = None,
    ) -> list[dict[str, Any]]:
        """Follow Hydra pagination links (hydra:view.hydra:next) until all pages are collected."""
        rows: list[dict[str, Any]] = []
        url: str | None = NED_UTILIZATIONS_URL
        next_params: dict[str, str | int] | None = params

        own_client = client is None
        http_client = client or httpx.Client(timeout=self.timeout)

        try:
            while url:
                resp = get_with_retry(http_client, url, headers=self.headers, params=next_params)
                envelope = NedHydraEnvelope.model_validate(resp.json())
                rows.extend(_member_to_bronze_dict(m) for m in envelope.members)

                next_link = envelope.view.next_link if envelope.view else None
                if next_link:
                    url = (
                        next_link
                        if next_link.startswith("http")
                        else f"{NED_BASE_URL}{next_link}"
                    )
                    next_params = None  # Query params are already embedded in hydra:next
                else:
                    url = None
        finally:
            if own_client:
                http_client.close()

        return rows

    def fetch_utilizations(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        series: Sequence[NedSeriesSpec] = NED_SERIES,
        classifications: Sequence[int] = NED_CLASSIFICATIONS,
        chunk_days: int = 14,
        request_delay: float = 0.2,
        client: httpx.Client | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all locked NED series (10Min renewables + 15Min fossil gas) in UTC chunks."""
        if start_utc.tzinfo is None:
            start_utc = start_utc.replace(tzinfo=UTC)
        if end_utc.tzinfo is None:
            end_utc = end_utc.replace(tzinfo=UTC)
        if start_utc >= end_utc:
            raise ValueError("start_utc must be strictly before end_utc.")

        all_rows: list[dict[str, Any]] = []
        own_client = client is None
        http_client = client or httpx.Client(timeout=self.timeout)

        try:
            cursor = start_utc
            first_req = True
            while cursor < end_utc:
                chunk_end = min(cursor + timedelta(days=chunk_days), end_utc)
                after_str = cursor.astimezone(UTC).strftime("%Y-%m-%d")
                before_str = chunk_end.astimezone(UTC).strftime("%Y-%m-%d")
                # If end falls mid-day UTC, advance strictly_before by 1 day so the day is covered.
                if chunk_end.astimezone(UTC).time() != datetime.min.time():
                    before_str = (
                        chunk_end.astimezone(UTC).date() + timedelta(days=1)
                    ).strftime("%Y-%m-%d")

                for spec in series:
                    for cls_id in classifications:
                        if not first_req and request_delay > 0:
                            time.sleep(request_delay)
                        first_req = False
                        params: dict[str, str | int] = {
                            "point": NED_POINT_NL,
                            "type": spec.type_id,
                            "granularity": spec.granularity_id,
                            "granularitytimezone": NED_TZ_UTC,
                            "classification": cls_id,
                            "activity": NED_ACTIVITY_PROVIDING,
                            "validfrom[after]": after_str,
                            "validfrom[strictly_before]": before_str,
                        }
                        all_rows.extend(self.fetch_paginated(params, client=http_client))

                cursor = chunk_end
        finally:
            if own_client:
                http_client.close()

        return all_rows
