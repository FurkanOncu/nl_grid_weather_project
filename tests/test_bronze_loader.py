"""Offline DuckDB Bronze ingestion tests using local JSON fixtures."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from src.clients.knmi import parse_knmi_payload
from src.clients.ned import parse_ned_payload
from src.clients.tennet import parse_tennet_payload
from src.load_bronze import (
    ensure_bronze_tables,
    load_knmi_rows,
    load_ned_rows,
    load_tennet_rows,
)

SLICES_DIR = Path("data/samples/eda_slices")


def test_bronze_load_preserves_nulls_and_is_append_only(tmp_path: Path) -> None:
    db_path = tmp_path / "test_grid.duckdb"
    tennet_rows = parse_tennet_payload(
        json.loads((SLICES_DIR / "tennet_dst_fallback.json").read_text(encoding="utf-8"))
    )
    ned_rows = parse_ned_payload(
        json.loads((SLICES_DIR / "ned_multiday_dec.json").read_text(encoding="utf-8"))
    )
    knmi_rows = parse_knmi_payload(
        json.loads((SLICES_DIR / "knmi_dst_fallback.json").read_text(encoding="utf-8"))
    )

    ts1 = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    ts2 = datetime(2026, 12, 9, 13, 0, tzinfo=UTC)

    with duckdb.connect(str(db_path)) as con:
        ensure_bronze_tables(con)

        assert load_tennet_rows(con, tennet_rows, ingested_at=ts1) == len(tennet_rows)
        assert load_ned_rows(con, ned_rows, ingested_at=ts1) == len(ned_rows)
        assert load_knmi_rows(con, knmi_rows, ingested_at=ts1) == len(knmi_rows)

        # Verify structural NULLs preserved in TenneT
        null_dispatch_up = con.execute(
            "SELECT COUNT(*) FROM bronze.raw_tennet_prices WHERE dispatch_up IS NULL"
        ).fetchone()[0]
        assert null_dispatch_up > 0

        # Verify IJmuiden NULLs preserved in KNMI
        ijmuiden_non_null_qg = con.execute(
            "SELECT COUNT(*) FROM bronze.raw_knmi_weather "
            "WHERE station_id = '0-20000-0-06225' AND qg IS NOT NULL"
        ).fetchone()[0]
        assert ijmuiden_non_null_qg == 0

        # Append-only second load increases row count
        assert load_tennet_rows(con, tennet_rows[:10], ingested_at=ts2) == 10
        total_tennet = con.execute("SELECT COUNT(*) FROM bronze.raw_tennet_prices").fetchone()[0]
        assert total_tennet == len(tennet_rows) + 10


def test_bronze_load_all_null_optional_column_and_empty_batch() -> None:
    knmi_rows = parse_knmi_payload(
        json.loads((SLICES_DIR / "knmi_dst_fallback.json").read_text(encoding="utf-8"))
    )
    ijmuiden_only = [r for r in knmi_rows if r["station_id"] == "0-20000-0-06225"]

    with duckdb.connect(":memory:") as con:
        assert load_knmi_rows(con, []) == 0
        # Even when qg and ta are 100% None in the batch, explicit DDL types must succeed
        inserted = load_knmi_rows(con, ijmuiden_only)
        assert inserted == 144
        schema_df = con.execute("DESCRIBE bronze.raw_knmi_weather").fetchdf()
        col_types = dict(schema_df[["column_name", "column_type"]].values)
        assert col_types["qg"] == "DOUBLE"
        assert col_types["ta"] == "DOUBLE"
