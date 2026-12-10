"""Export Gold Star Schema tables from DuckDB to Parquet for Power BI Desktop."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from src.config import Settings

GOLD_TABLES: tuple[str, ...] = (
    "fct_grid_imbalance_15m",
    "dim_calendar",
    "dim_weather_station",
    "dim_energy_type",
)


def export_gold_to_parquet(
    duckdb_path: Path | None = None,
    output_dir: Path = Path("C:/data/gold_parquet"),
) -> dict[str, Path]:
    """Export all Gold tables from DuckDB into typed Parquet files."""
    cfg = Settings()
    db_path = Path(duckdb_path or cfg.duckdb_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    exported: dict[str, Path] = {}
    with duckdb.connect(str(db_path), read_only=True) as con:
        for table in GOLD_TABLES:
            dest = (output_dir / f"{table}.parquet").resolve()
            dest_sql = dest.as_posix().replace("'", "''")
            con.execute(f"COPY gold.{table} TO '{dest_sql}' (FORMAT PARQUET)")
            exported[table] = dest
    return exported


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Gold tables to Parquet for Power BI.")
    parser.add_argument("--duckdb-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("C:/data/gold_parquet"))
    args = parser.parse_args()

    exported = export_gold_to_parquet(duckdb_path=args.duckdb_path, output_dir=args.output_dir)
    for tbl, path in exported.items():
        size_kb = path.stat().st_size / 1024
        print(f"Exported gold.{tbl} -> {path} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
