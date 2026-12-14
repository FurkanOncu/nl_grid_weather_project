"""Append-only Bronze ingestion into DuckDB for TenneT, NED.nl, and KNMI EDR."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.clients.knmi import KnmiClient
from src.clients.ned import NedClient
from src.clients.tennet import TennetClient
from src.config import Settings

BRONZE_DDL = """
CREATE SCHEMA IF NOT EXISTS bronze;

CREATE TABLE IF NOT EXISTS bronze.raw_tennet_prices (
    time_interval_start_local VARCHAR NOT NULL,
    time_interval_end_local   VARCHAR NOT NULL,
    isp                       VARCHAR NOT NULL,
    incident_reserve_up       VARCHAR,
    incident_reserve_down     VARCHAR,
    dispatch_up               VARCHAR,
    dispatch_down             VARCHAR,
    shortage                  VARCHAR,
    surplus                   VARCHAR,
    regulation_state          INTEGER NOT NULL,
    regulating_condition      VARCHAR,
    mrid                      VARCHAR,
    price_unit                VARCHAR,
    currency                  VARCHAR,
    ingested_at               TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS bronze.raw_ned_utilization (
    ned_id              BIGINT NOT NULL,
    point_uri           VARCHAR NOT NULL,
    type_uri            VARCHAR NOT NULL,
    granularity_uri     VARCHAR NOT NULL,
    granularity_tz_uri  VARCHAR NOT NULL,
    activity_uri        VARCHAR NOT NULL,
    classification_uri  VARCHAR NOT NULL,
    capacity            DOUBLE,
    volume              DOUBLE,
    percentage          DOUBLE,
    emission            DOUBLE,
    emissionfactor      DOUBLE,
    validfrom           VARCHAR NOT NULL,
    validto             VARCHAR NOT NULL,
    lastupdate          VARCHAR NOT NULL,
    ingested_at         TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS bronze.raw_knmi_weather (
    station_id       VARCHAR NOT NULL,
    station_name     VARCHAR,
    is_coastal       BOOLEAN,
    lon              DOUBLE NOT NULL,
    lat              DOUBLE NOT NULL,
    timestamp_utc    VARCHAR NOT NULL,
    ff               DOUBLE,
    qg               DOUBLE,
    ta               DOUBLE,
    has_wind_sensor  BOOLEAN NOT NULL,
    has_solar_sensor BOOLEAN NOT NULL,
    has_temp_sensor  BOOLEAN NOT NULL,
    ingested_at      TIMESTAMPTZ NOT NULL
);
"""

_TENNET_COLS = [
    "time_interval_start_local",
    "time_interval_end_local",
    "isp",
    "incident_reserve_up",
    "incident_reserve_down",
    "dispatch_up",
    "dispatch_down",
    "shortage",
    "surplus",
    "regulation_state",
    "regulating_condition",
    "mrid",
    "price_unit",
    "currency",
    "ingested_at",
]

_NED_COLS = [
    "ned_id",
    "point_uri",
    "type_uri",
    "granularity_uri",
    "granularity_tz_uri",
    "activity_uri",
    "classification_uri",
    "capacity",
    "volume",
    "percentage",
    "emission",
    "emissionfactor",
    "validfrom",
    "validto",
    "lastupdate",
    "ingested_at",
]

_KNMI_COLS = [
    "station_id",
    "station_name",
    "is_coastal",
    "lon",
    "lat",
    "timestamp_utc",
    "ff",
    "qg",
    "ta",
    "has_wind_sensor",
    "has_solar_sensor",
    "has_temp_sensor",
    "ingested_at",
]

#executes the ddl sql
def ensure_bronze_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Create the bronze schema and raw append-only tables if they do not exist."""
    con.execute(BRONZE_DDL)

#temporary views
def _append_rows(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    columns: list[str],
    rows: list[dict[str, Any]],
    ingested_at: datetime,
) -> int:
    """Append raw rows into a Bronze DuckDB table with a uniform ingested_at timestamp."""
    if not rows:
        return 0

    df = pd.DataFrame(rows)
    df["ingested_at"] = ingested_at
    df = df[columns]

    view_name = f"_staging_{table_name.replace('.', '_')}"
    con.register(view_name, df)
    try:
        col_list = ", ".join(columns)
        con.execute(
            f"INSERT INTO {table_name} ({col_list}) SELECT {col_list} FROM {view_name}"
        )
    finally:
        con.unregister(view_name)

    return len(df)

#registers temporary view ensures the view is cleaned after. prevents data loss.
def load_tennet_rows(
    con: duckdb.DuckDBPyConnection, # accepts an open DuckDB
    rows: list[dict[str, Any]], #epects the flat raw 
    ingested_at: datetime | None = None,
) -> int:
    ensure_bronze_tables(con)
    ts = ingested_at or datetime.now(UTC)
    return _append_rows(con, "bronze.raw_tennet_prices", _TENNET_COLS, rows, ts)


def load_ned_rows(
    con: duckdb.DuckDBPyConnection,
    rows: list[dict[str, Any]],
    ingested_at: datetime | None = None,
) -> int:
    ensure_bronze_tables(con)
    ts = ingested_at or datetime.now(UTC)
    return _append_rows(con, "bronze.raw_ned_utilization", _NED_COLS, rows, ts)


def load_knmi_rows(
    con: duckdb.DuckDBPyConnection,
    rows: list[dict[str, Any]],
    ingested_at: datetime | None = None,
) -> int:
    ensure_bronze_tables(con)
    ts = ingested_at or datetime.now(UTC)
    return _append_rows(con, "bronze.raw_knmi_weather", _KNMI_COLS, rows, ts)


def run_bronze_ingestion(
    start_utc: datetime,
    end_utc: datetime,
    *,
    sources: Sequence[str] = ("tennet", "ned", "knmi"),
    settings: Settings | None = None,
    duckdb_path: Path | None = None,
) -> dict[str, int]:
    """Fetch raw records from the requested APIs for [start_utc, end_utc) and append to Bronze."""
    cfg = settings or Settings()
    db_path = Path(duckdb_path or cfg.duckdb_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    ingested_at = datetime.now(UTC)
    counts: dict[str, int] = {}

    with duckdb.connect(str(db_path)) as con:
        ensure_bronze_tables(con)

        if "tennet" in sources:
            tennet_rows = TennetClient(cfg.tennet_api_key).fetch_settlement_prices(
                start_utc, end_utc
            )
            counts["tennet"] = load_tennet_rows(con, tennet_rows, ingested_at=ingested_at)

        if "ned" in sources:
            ned_rows = NedClient(cfg.ned_api_key).fetch_utilizations(start_utc, end_utc)
            counts["ned"] = load_ned_rows(con, ned_rows, ingested_at=ingested_at)

        if "knmi" in sources:
            knmi_rows = KnmiClient(cfg.knmi_api_key).fetch_observations(start_utc, end_utc)
            counts["knmi"] = load_knmi_rows(con, knmi_rows, ingested_at=ingested_at)

    return counts

# Standardizes date strings into UTC timestamps to prevent timezone errors across ingestion runs.
def _parse_utc_date(date_str: str) -> datetime:
    return datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=UTC)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest raw TenneT, NED.nl, and KNMI EDR data into DuckDB Bronze."
    )
    parser.add_argument(
        "--start-date",
        type=_parse_utc_date,
        help="Inclusive UTC start date (YYYY-MM-DD). Overrides --lookback-days.",
    )
    parser.add_argument(
        "--end-date",
        type=_parse_utc_date,
        help="Exclusive UTC end date (YYYY-MM-DD). Defaults to tomorrow UTC midnight.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=5,
        help="Rolling lookback window in days when --start-date is omitted (default: 5).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["tennet", "ned", "knmi"],
        default=["tennet", "ned", "knmi"],
        help="Subset of sources to ingest (default: all three).",
    )
    parser.add_argument(
        "--duckdb-path",
        type=Path,
        default=None,
        help="Override DUCKDB_PATH from .env.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    now_utc = datetime.now(UTC)
    today_midnight = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)

    end_utc = args.end_date or (today_midnight + timedelta(days=1))
    start_utc = args.start_date or (today_midnight - timedelta(days=args.lookback_days))

    counts = run_bronze_ingestion(
        start_utc,
        end_utc,
        sources=args.sources,
        duckdb_path=args.duckdb_path,
    )
    print(f"Bronze ingestion complete for [{start_utc.isoformat()} -> {end_utc.isoformat()}):")
    for src_name, n_rows in counts.items():
        print(f"  - {src_name}: {n_rows} rows appended")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
