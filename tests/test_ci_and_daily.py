"""Tests for offline CI DuckDB seeding, Gold Parquet export, and daily runner."""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.export_gold import GOLD_TABLES, export_gold_to_parquet
from src.run_daily import build_parser, run_daily_pipeline
from src.seed_ci_duckdb import seed_bronze_from_fixtures


def test_seed_ci_duckdb_loads_both_slices(tmp_path: Path) -> None:
    db_path = tmp_path / "ci_seed.duckdb"
    counts = seed_bronze_from_fixtures(db_path)

    assert counts["tennet"] == 296 + 108
    assert counts["ned"] == 2592 + 864
    assert counts["knmi"] == 2160 + 720

    with duckdb.connect(str(db_path), read_only=True) as con:
        n_tennet = con.execute("SELECT COUNT(*) FROM bronze.raw_tennet_prices").fetchone()[0]
        assert n_tennet == counts["tennet"]


def test_daily_pipeline_cli_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.lookback_days == 5
    assert args.skip_ingest is False
    assert args.skip_export is False


def test_daily_pipeline_end_to_end_offline(tmp_path: Path) -> None:
    db_path = tmp_path / "ci_e2e.duckdb"
    parquet_dir = tmp_path / "gold_parquet"

    seed_bronze_from_fixtures(db_path)
    run_daily_pipeline(
        duckdb_path=db_path,
        parquet_dir=parquet_dir,
        skip_ingest=True,
    )

    exported = export_gold_to_parquet(duckdb_path=db_path, output_dir=parquet_dir)
    assert set(exported.keys()) == set(GOLD_TABLES)
    for path in exported.values():
        assert path.exists() and path.stat().st_size > 0
