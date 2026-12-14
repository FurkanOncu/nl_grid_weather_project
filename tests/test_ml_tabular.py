"""Unit tests for tabular model utilities and aligned OOT split slicing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ml.models_tabular import (
    build_logistic_pipeline,
    build_xgb_classifier,
    evaluate_expanding_cv,
    predict_base_rate,
    predict_hour_weekend_lookup,
    predict_persistence,
    prepare_aligned_splits,
)
from src.ml.splits import SplitConfig


def _synthetic_long_df(n_days: int = 240) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=n_days * 96, freq="15min", tz="UTC")
    rng = np.random.default_rng(123)
    n = len(ts)
    hour = ts.tz_convert("Europe/Amsterdam").hour
    # Give midday slightly negative prices so models have real learnable signal
    base = np.where((hour >= 11) & (hour <= 15), -10.0, 75.0)
    surplus = base + rng.normal(0.0, 50.0, size=n)
    return pd.DataFrame(
        {
            "start_utc": ts,
            "end_utc": ts + pd.Timedelta(minutes=15),
            "local_date": ts.tz_convert("Europe/Amsterdam").date,
            "is_dst": False,
            "surplus_price_eur_mwh": surplus,
            "shortage_price_eur_mwh": surplus + 20.0,
            "imbalance_spread_eur_mwh": np.full(n, 20.0),
            "regulation_state": np.where(surplus < 0, -1, 1),
            "y_neg_surplus": (surplus < 0).astype(np.int8),
            "coastal_wind_speed_ms": rng.uniform(2.0, 14.0, size=n),
            "inland_wind_speed_ms": rng.uniform(1.0, 9.0, size=n),
            "national_wind_speed_ms": rng.uniform(1.5, 11.0, size=n),
            "delta_coastal_wind_ms": rng.normal(0.0, 0.4, size=n),
            "national_solar_irradiance_wm2": np.where((hour >= 10) & (hour <= 16), 500.0, 10.0),
            "national_air_temp_c": rng.uniform(5.0, 22.0, size=n),
            "solar_actual_mw": np.where((hour >= 10) & (hour <= 16), 5000.0, 0.0),
            "wind_total_actual_mw": rng.uniform(500.0, 5000.0, size=n),
            "fossil_gas_actual_mw": rng.uniform(1000.0, 4000.0, size=n),
            "total_renewable_actual_mw": rng.uniform(1000.0, 10000.0, size=n),
            "wind_total_forecast_error_mw": rng.normal(0.0, 200.0, size=n),
            "solar_forecast_error_mw": rng.normal(0.0, 150.0, size=n),
            "solar_forecast_mw": np.where((hour >= 10) & (hour <= 16), 5200.0, 0.0),
            "wind_onshore_forecast_mw": rng.uniform(200.0, 2500.0, size=n),
            "wind_offshore_forecast_mw": rng.uniform(300.0, 2500.0, size=n),
            "wind_total_forecast_mw": rng.uniform(500.0, 5000.0, size=n),
            "fossil_gas_forecast_mw": rng.uniform(1000.0, 4000.0, size=n),
        }
    )


def test_prepare_aligned_splits_and_baselines() -> None:
    df = _synthetic_long_df(n_days=240)
    splits = prepare_aligned_splits(
        df,
        horizon_steps=4,
        experiment="C",
        split_config=SplitConfig(0.70, 0.10, 0.20, purge_hours=48),
    )

    assert (
        splits.val.meta["origin_start_utc"].min() - splits.train.meta["target_start_utc"].max()
    ) >= pd.Timedelta(hours=48)
    assert (
        splits.test.meta["origin_start_utc"].min() - splits.val.meta["target_start_utc"].max()
    ) >= pd.Timedelta(hours=48)

    p_base = predict_base_rate(splits.train.y, len(splits.val.y))
    p_pers = predict_persistence(splits.val.X)
    p_look = predict_hour_weekend_lookup(splits.train, splits.val)
    assert len(p_base) == len(p_pers) == len(p_look) == len(splits.val.y)

    lr = build_logistic_pipeline()
    lr.fit(splits.train.X, splits.train.y)
    p_lr = lr.predict_proba(splits.val.X)[:, 1]
    assert np.all((p_lr >= 0.0) & (p_lr <= 1.0))

    xgb = build_xgb_classifier(n_estimators=20, max_depth=3, n_jobs=2)
    xgb.fit(splits.train.X, splits.train.y)
    p_xgb = xgb.predict_proba(splits.val.X)[:, 1]
    assert np.all((p_xgb >= 0.0) & (p_xgb <= 1.0))

    fold_df, summary = evaluate_expanding_cv(
        splits.train,
        lambda: build_logistic_pipeline(),
        n_splits=3,
        val_days=14,
        purge_hours=48,
    )
    assert len(fold_df) == 3
    assert summary["cv_pr_auc"] > float(splits.train.y.mean()) + 0.20
