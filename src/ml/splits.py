"""Chronological Out-of-Time (OOT) splitting and Expanding-Window CV utilities.

Enforces strict temporal separation with configurable purge gaps so lagged features,
rolling windows, and multi-step horizons never leak across split boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import Settings

ISPS_PER_HOUR = 4
DEFAULT_PURGE_HOURS = 48

GOLD_QUERY = """
SELECT
    f.*,
    c.local_year,
    c.local_month,
    c.local_month_name,
    c.local_day,
    c.local_hour,
    c.local_minute,
    c.local_iso_dow,
    c.local_day_name,
    c.is_weekend,
    c.utc_hour,
    c.utc_offset_hours,
    c.is_dst,
    c.season,
    c.is_dst_transition_day
FROM gold.fct_grid_imbalance_15m AS f
INNER JOIN gold.dim_calendar AS c
    ON f.start_utc = c.start_utc
ORDER BY f.start_utc ASC
"""


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for the locked chronological 3-way OOT split."""

    train_frac: float = 0.70
    val_frac: float = 0.10
    test_frac: float = 0.20
    purge_hours: int = DEFAULT_PURGE_HOURS

    def __post_init__(self) -> None:
        total = self.train_frac + self.val_frac + self.test_frac
        if not np.isclose(total, 1.0):
            raise ValueError(f"Split fractions must sum to 1.0, got {total:.4f}")
        if self.purge_hours < 0:
            raise ValueError("purge_hours must be non-negative.")

    @property
    def purge_steps(self) -> int:
        return self.purge_hours * ISPS_PER_HOUR


@dataclass(frozen=True)
class OOTSplit:
    """Container holding strictly non-overlapping chronological Train, Val, and Test frames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    config: SplitConfig


def load_gold_dataset(duckdb_path: Path | str | None = None) -> pd.DataFrame:
    """Load the joined Gold 15-minute fact + calendar table sorted strictly by start_utc."""
    db_path = Path(duckdb_path) if duckdb_path is not None else Path(Settings().duckdb_path)
    with duckdb.connect(str(db_path), read_only=True) as con:
        df = con.execute(GOLD_QUERY).fetchdf()

    df["start_utc"] = pd.to_datetime(df["start_utc"], utc=True)
    df["end_utc"] = pd.to_datetime(df["end_utc"], utc=True)
    df = df.sort_values("start_utc").reset_index(drop=True)

    if not df["start_utc"].is_monotonic_increasing or df["start_utc"].duplicated().any():
        raise ValueError("Gold dataset must have strictly increasing, unique start_utc timestamps.")

    df["y_neg_surplus"] = (df["surplus_price_eur_mwh"] < 0.0).astype(np.int8)
    return df


def make_oot_split(df: pd.DataFrame, config: SplitConfig | None = None) -> OOTSplit:
    """Create a strict chronological Train / Val / Test split with purge gaps between splits."""
    cfg = config or SplitConfig()
    ordered = df.sort_values("start_utc").reset_index(drop=True)
    n = len(ordered)
    gap = cfg.purge_steps

    train_end = int(n * cfg.train_frac)
    val_end = int(n * (cfg.train_frac + cfg.val_frac))

    train = ordered.iloc[:train_end].copy()
    val = ordered.iloc[train_end + gap : val_end].copy()
    test = ordered.iloc[val_end + gap :].copy()

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise ValueError("One or more OOT splits are empty after applying the purge gap.")

    min_gap = pd.Timedelta(hours=cfg.purge_hours)
    actual_tv_gap = val["start_utc"].min() - train["start_utc"].max()
    actual_vt_gap = test["start_utc"].min() - val["start_utc"].max()

    if actual_tv_gap < min_gap:
        raise AssertionError(
            f"Train->Val gap ({actual_tv_gap}) is smaller than required purge ({min_gap})."
        )
    if actual_vt_gap < min_gap:
        raise AssertionError(
            f"Val->Test gap ({actual_vt_gap}) is smaller than required purge ({min_gap})."
        )

    return OOTSplit(train=train, val=val, test=test, config=cfg)


def make_expanding_cv_splits(
    train_df: pd.DataFrame,
    *,
    n_splits: int = 5,
    val_days: int = 28,
    purge_hours: int = DEFAULT_PURGE_HOURS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build chronological expanding-window CV folds strictly inside the training set.

    Places `n_splits` contiguous `val_days` validation blocks at the tail of `train_df`,
    inserting a `purge_hours` buffer before each fold's validation window so rolling windows
    and multi-step targets never bleed into validation.
    """
    n = len(train_df)
    val_steps = val_days * 24 * ISPS_PER_HOUR
    gap_steps = purge_hours * ISPS_PER_HOUR

    first_val_start = n - n_splits * val_steps
    if first_val_start - gap_steps < val_steps:
        raise ValueError(
            f"Training frame ({n} rows) is too short for {n_splits} folds of {val_days} days."
        )

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_start = first_val_start + k * val_steps
        val_end = val_start + val_steps
        tr_end = val_start - gap_steps

        tr_idx = np.arange(0, tr_end, dtype=np.int64)
        va_idx = np.arange(val_start, val_end, dtype=np.int64)
        folds.append((tr_idx, va_idx))

    return folds


def summarize_oot_split(split: OOTSplit) -> pd.DataFrame:
    """Return a compact audit table describing each chronological split."""
    rows = []
    split_frames = [
        ("Train", split.train),
        ("Validation", split.val),
        ("Locked Test", split.test),
    ]
    for name, frame in split_frames:
        pos = int(frame["y_neg_surplus"].sum())
        n_rows = len(frame)
        is_neg = frame["y_neg_surplus"] == 1
        prev_not_neg = frame["y_neg_surplus"].shift(1, fill_value=0) == 0
        ep_starts = int((is_neg & prev_not_neg).sum())
        rows.append(
            {
                "split": name,
                "start_utc": frame["start_utc"].min(),
                "end_utc": frame["start_utc"].max(),
                "n_isps": n_rows,
                "n_days": round(n_rows / 96.0, 1),
                "n_neg_surplus": pos,
                "prevalence_pct": round(100.0 * pos / n_rows, 2),
                "n_episodes": ep_starts,
            }
        )
    return pd.DataFrame(rows)
