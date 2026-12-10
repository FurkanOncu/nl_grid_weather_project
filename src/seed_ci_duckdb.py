"""Seed a compact DuckDB Bronze database from committed offline fixtures for CI."""

from __future__ import annotations

import argparse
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

DEFAULT_SLICES_DIR = Path("data/samples/eda_slices")
CI_SLICES: tuple[str, ...] = ("multiday_dec", "dst_fallback")


def seed_bronze_from_fixtures(
    duckdb_path: Path,
    *,
    slices_dir: Path = DEFAULT_SLICES_DIR,
    slices: tuple[str, ...] = CI_SLICES,
) -> dict[str, int]:
    """Load committed offline JSON slice fixtures into a fresh Bronze DuckDB file."""
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    if duckdb_path.exists():
        duckdb_path.unlink()

    ingested_at = datetime.now(UTC)
    counts = {"tennet": 0, "ned": 0, "knmi": 0}

    with duckdb.connect(str(duckdb_path)) as con:
        ensure_bronze_tables(con)

        for slice_name in slices:
            tennet_payload = json.loads(
                (slices_dir / f"tennet_{slice_name}.json").read_text(encoding="utf-8")
            )
            ned_payload = json.loads(
                (slices_dir / f"ned_{slice_name}.json").read_text(encoding="utf-8")
            )
            knmi_payload = json.loads(
                (slices_dir / f"knmi_{slice_name}.json").read_text(encoding="utf-8")
            )

            counts["tennet"] += load_tennet_rows(
                con, parse_tennet_payload(tennet_payload), ingested_at=ingested_at
            )
            counts["ned"] += load_ned_rows(
                con, parse_ned_payload(ned_payload), ingested_at=ingested_at
            )
            counts["knmi"] += load_knmi_rows(
                con, parse_knmi_payload(knmi_payload), ingested_at=ingested_at
            )

    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed an offline Bronze DuckDB for CI.")
    parser.add_argument(
        "--duckdb-path",
        type=Path,
        default=Path("C:/data/ci_nl_grid.duckdb"),
        help="Destination DuckDB path for CI seed.",
    )
    args = parser.parse_args()

    counts = seed_bronze_from_fixtures(args.duckdb_path)
    print(f"Seeded CI DuckDB at {args.duckdb_path}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
