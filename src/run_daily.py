"""One-shot daily pipeline runner: Bronze lookback -> dbt build -> Gold Parquet export."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.config import Settings
from src.export_gold import export_gold_to_parquet
from src.load_bronze import run_bronze_ingestion

DBT_PROJECT_DIR = Path("dbt_nl_grid")


def run_dbt_build(duckdb_path: Path, dbt_dir: Path = DBT_PROJECT_DIR) -> None:
    """Invoke `dbt build` via the current Python environment's dbt CLI."""
    env = os.environ.copy()
    env["DUCKDB_PATH"] = str(duckdb_path)

    cmd = [
        sys.executable,
        "-m",
        "dbt.cli.main",
        "build",
        "--project-dir",
        str(dbt_dir),
        "--profiles-dir",
        str(dbt_dir),
    ]
    subprocess.run(cmd, env=env, check=True)


def run_daily_pipeline(
    *,
    lookback_days: int = 5,
    duckdb_path: Path | None = None,
    parquet_dir: Path = Path("C:/data/gold_parquet"),
    skip_ingest: bool = False,
    skip_export: bool = False,
) -> dict[str, int]:
    """Execute one full incremental Bronze -> Silver/Gold -> Parquet refresh cycle."""
    cfg = Settings()
    db_path = Path(duckdb_path or cfg.duckdb_path)

    counts: dict[str, int] = {}
    if not skip_ingest:
        now_utc = datetime.now(UTC)
        today_midnight = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
        start_utc = today_midnight - timedelta(days=lookback_days)
        end_utc = today_midnight + timedelta(days=1)
        counts = run_bronze_ingestion(
            start_utc,
            end_utc,
            settings=cfg,
            duckdb_path=db_path,
        )
        print(f"Bronze lookback complete ({lookback_days}d): {counts}")

    run_dbt_build(db_path)

    if not skip_export:
        exported = export_gold_to_parquet(duckdb_path=db_path, output_dir=parquet_dir)
        print(f"Exported {len(exported)} Gold Parquet files to {parquet_dir}")

    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one-shot rolling Bronze -> dbt Silver/Gold -> Parquet refresh."
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=5,
        help="Rolling lookback days for Bronze ingestion (default: 5).",
    )
    parser.add_argument("--duckdb-path", type=Path, default=None)
    parser.add_argument("--parquet-dir", type=Path, default=Path("C:/data/gold_parquet"))
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_daily_pipeline(
        lookback_days=args.lookback_days,
        duckdb_path=args.duckdb_path,
        parquet_dir=args.parquet_dir,
        skip_ingest=args.skip_ingest,
        skip_export=args.skip_export,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
