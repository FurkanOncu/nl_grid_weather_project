"""Project settings and locked data-scope definitions."""

from dataclasses import dataclass
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class KnmiStationSpec:
    """Metadata and expected sensor coverage for a KNMI 10-minute station."""

    station_id: str
    name: str
    region: str
    is_coastal: bool
    has_wind_sensor: bool = True
    has_solar_sensor: bool = True
    has_temp_sensor: bool = True


@dataclass(frozen=True)
class NedSeriesSpec:
    """NED.nl utilization series specification for Bronze ingestion."""

    type_id: int
    fuel_name: str
    granularity_id: int  # 3 = 10Min, 4 = 15Min


class Settings(BaseSettings):
    """Runtime configuration loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    tennet_api_key: str = Field(default="", alias="TENNET_API_KEY")
    ned_api_key: str = Field(default="", alias="NED_API_KEY")
    knmi_api_key: str = Field(default="", alias="KNMI_API_KEY")
    duckdb_path: Path = Field(default=Path("C:/data/nl_grid.duckdb"), alias="DUCKDB_PATH")


# Locked KNMI station scope: 5 core geographically diverse stations + De Kooy
# (all-sensor northern coastal reference to pair with wind-only IJmuiden 06225).
KNMI_STATIONS: tuple[KnmiStationSpec, ...] = (
    KnmiStationSpec(
        station_id="0-20000-0-06260",
        name="De Bilt",
        region="Inland / Central",
        is_coastal=False,
    ),
    KnmiStationSpec(
        station_id="0-20000-0-06225",
        name="IJmuiden",
        region="North Sea Coast",
        is_coastal=True,
        has_wind_sensor=True,
        has_solar_sensor=False,
        has_temp_sensor=False,
    ),
    KnmiStationSpec(
        station_id="0-20000-0-06235",
        name="De Kooy",
        region="North Holland Coast",
        is_coastal=True,
    ),
    KnmiStationSpec(
        station_id="0-20000-0-06330",
        name="Hoek van Holland",
        region="South Holland Coast",
        is_coastal=True,
    ),
    KnmiStationSpec(
        station_id="0-20000-0-06310",
        name="Vlissingen",
        region="Southwest Coast",
        is_coastal=True,
    ),
    KnmiStationSpec(
        station_id="0-20000-0-06280",
        name="Eelde",
        region="North / Groningen",
        is_coastal=False,
    ),
)

KNMI_STATION_MAP: dict[str, KnmiStationSpec] = {s.station_id: s for s in KNMI_STATIONS}
KNMI_PARAMETERS: tuple[str, ...] = ("ff", "qg", "ta")

# Locked NED.nl utilization scope (point=0 Nederland, activity=1 Providing, tz=0 UTC).
# FossilGasPower (18) is only published at 15Min (granularity=4) and Hour (5), not 10Min (3).
NED_SERIES: tuple[NedSeriesSpec, ...] = (
    NedSeriesSpec(type_id=1, fuel_name="wind_onshore", granularity_id=3),
    NedSeriesSpec(type_id=2, fuel_name="solar", granularity_id=3),
    NedSeriesSpec(type_id=17, fuel_name="wind_offshore", granularity_id=3),
    NedSeriesSpec(type_id=18, fuel_name="fossil_gas", granularity_id=4),
)

NED_CLASSIFICATIONS: tuple[int, ...] = (1, 2)  # 1 = Forecast, 2 = Current (Actual)
NED_POINT_NL: int = 0
NED_ACTIVITY_PROVIDING: int = 1
NED_TZ_UTC: int = 0
