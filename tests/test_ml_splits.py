"""Unit tests for chronological OOT splitting and expanding-window temporal CV."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.splits import (
    SplitConfig,
    make_expanding_cv_splits,
    make_oot_split,
    summarize_oot_split,
)


def _synthetic_grid_df(n_days: int = 400) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=n_days * 96, freq="15min", tz="UTC")
    rng = np.random.default_rng(42)
    prices = rng.normal(loc=80.0, scale=90.0, size=len(ts))
    return pd.DataFrame(
        {
            "start_utc": ts,
            "end_utc": ts + pd.Timedelta(minutes=15),
            "surplus_price_eur_mwh": prices,
            "y_neg_surplus": (prices < 0).astype(np.int8),
        }
    )


def test_oot_split_enforces_70_10_20_and_48h_purge_gap() -> None:
    df = _synthetic_grid_df(n_days=300)
    cfg = SplitConfig(train_frac=0.70, val_frac=0.10, test_frac=0.20, purge_hours=48)
    split = make_oot_split(df, cfg)

    # Strictly chronological and zero overlap
    assert split.train["start_utc"].max() < split.val["start_utc"].min()
    assert split.val["start_utc"].max() < split.test["start_utc"].min()

    # Exact >= 48h purge gap between splits
    assert (split.val["start_utc"].min() - split.train["start_utc"].max()) >= pd.Timedelta(hours=48)
    assert (split.test["start_utc"].min() - split.val["start_utc"].max()) >= pd.Timedelta(hours=48)

    # Exact row counts match 70/10/20 minus two 48h (192-ISP) purge gaps
    assert len(split.train) + len(split.val) + len(split.test) == len(df) - 2 * 192

    summary = summarize_oot_split(split)
    assert list(summary["split"]) == ["Train", "Validation", "Locked Test"]


def test_expanding_cv_splits_are_strictly_forward_with_purge_gap() -> None:
    df = _synthetic_grid_df(n_days=400)
    folds = make_expanding_cv_splits(df, n_splits=5, val_days=28, purge_hours=48)
    assert len(folds) == 5

    prev_train_len = 0
    for tr_idx, va_idx in folds:
        assert len(tr_idx) > prev_train_len
        prev_train_len = len(tr_idx)
        assert tr_idx[-1] < va_idx[0]
        # Exact 48h (192 ISPs) purge gap between train end and validation start
        assert va_idx[0] - tr_idx[-1] - 1 == 192
        assert len(va_idx) == 28 * 96


def test_split_config_rejects_invalid_fractions() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        SplitConfig(train_frac=0.60, val_frac=0.20, test_frac=0.30)
