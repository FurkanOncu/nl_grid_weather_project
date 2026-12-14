"""Strict anti-leakage causality tests for features.py and unit tests for metrics.py."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ml.features import build_feature_table
from src.ml.metrics import (
    day_block_bootstrap_ci,
    evaluate_probabilities,
    optimize_bess_threshold,
    simulate_bess_backtest,
)


def _synthetic_gold_df(n_days: int = 12) -> pd.DataFrame:
    ts = pd.date_range("2025-06-01", periods=n_days * 96, freq="15min", tz="UTC")
    rng = np.random.default_rng(7)
    n = len(ts)
    surplus = rng.normal(loc=40.0, scale=70.0, size=n)
    return pd.DataFrame(
        {
            "start_utc": ts,
            "end_utc": ts + pd.Timedelta(minutes=15),
            "local_date": ts.tz_convert("Europe/Amsterdam").date,
            "is_dst": True,
            "surplus_price_eur_mwh": surplus,
            "shortage_price_eur_mwh": surplus + np.abs(rng.normal(10.0, 20.0, size=n)),
            "imbalance_spread_eur_mwh": np.abs(rng.normal(10.0, 20.0, size=n)),
            "regulation_state": rng.choice([-1, 1, 2], size=n),
            "y_neg_surplus": (surplus < 0).astype(np.int8),
            "coastal_wind_speed_ms": rng.uniform(2.0, 15.0, size=n),
            "inland_wind_speed_ms": rng.uniform(1.0, 10.0, size=n),
            "national_wind_speed_ms": rng.uniform(1.5, 12.0, size=n),
            "delta_coastal_wind_ms": rng.normal(0.0, 0.5, size=n),
            "national_solar_irradiance_wm2": rng.uniform(0.0, 700.0, size=n),
            "national_air_temp_c": rng.uniform(8.0, 25.0, size=n),
            "solar_actual_mw": rng.uniform(0.0, 8000.0, size=n),
            "wind_total_actual_mw": rng.uniform(500.0, 6000.0, size=n),
            "fossil_gas_actual_mw": rng.uniform(1000.0, 5000.0, size=n),
            "total_renewable_actual_mw": rng.uniform(1000.0, 12000.0, size=n),
            "wind_total_forecast_error_mw": rng.normal(0.0, 300.0, size=n),
            "solar_forecast_error_mw": rng.normal(0.0, 200.0, size=n),
            "solar_forecast_mw": rng.uniform(0.0, 8000.0, size=n),
            "wind_onshore_forecast_mw": rng.uniform(200.0, 3000.0, size=n),
            "wind_offshore_forecast_mw": rng.uniform(300.0, 3000.0, size=n),
            "wind_total_forecast_mw": rng.uniform(500.0, 6000.0, size=n),
            "fossil_gas_forecast_mw": rng.uniform(1000.0, 5000.0, size=n),
        }
    )


def test_exp_b_is_strictly_causal_zero_future_leakage() -> None:
    """Perturbing all non-calendar columns at or after `t` must NOT alter Exp B features at `t`."""
    df1 = _synthetic_gold_df(n_days=12)
    df2 = df1.copy()

    # Pick an origin index well past the 7-day warm-up
    origin_idx = 900
    origin_ts = df1.loc[origin_idx, "start_utc"]

    # Corrupt EVERY observed market, weather, and NED column at >= origin_idx
    observed_float_cols = [
        "surplus_price_eur_mwh",
        "shortage_price_eur_mwh",
        "imbalance_spread_eur_mwh",
        "coastal_wind_speed_ms",
        "inland_wind_speed_ms",
        "national_wind_speed_ms",
        "delta_coastal_wind_ms",
        "national_solar_irradiance_wm2",
        "national_air_temp_c",
        "solar_actual_mw",
        "wind_total_actual_mw",
        "fossil_gas_actual_mw",
        "total_renewable_actual_mw",
        "wind_total_forecast_error_mw",
        "solar_forecast_error_mw",
    ]
    df2.loc[origin_idx:, observed_float_cols] = 99999.0
    df2.loc[origin_idx:, "regulation_state"] = 2
    df2.loc[origin_idx:, "y_neg_surplus"] = 1

    for h in (4, 12):
        ds1 = build_feature_table(df1, horizon_steps=h, experiment="B")
        ds2 = build_feature_table(df2, horizon_steps=h, experiment="B")

        pos1 = ds1.meta.index[ds1.meta["origin_start_utc"] == origin_ts][0]
        pos2 = ds2.meta.index[ds2.meta["origin_start_utc"] == origin_ts][0]
        pd.testing.assert_series_equal(ds1.X.iloc[pos1], ds2.X.iloc[pos2], check_names=False)


def test_ned_actuals_honor_24h_publication_lag() -> None:
    """Perturbing NED actuals within the last 23h45m before `t` must NOT affect Exp B at `t`."""
    df1 = _synthetic_gold_df(n_days=12)
    df2 = df1.copy()
    origin_idx = 900
    origin_ts = df1.loc[origin_idx, "start_utc"]

    # Corrupt NED actuals from t - 95 (23h45m ago) onward
    ned_actual_cols = [
        "solar_actual_mw",
        "wind_total_actual_mw",
        "fossil_gas_actual_mw",
        "total_renewable_actual_mw",
        "wind_total_forecast_error_mw",
        "solar_forecast_error_mw",
    ]
    df2.loc[origin_idx - 95 :, ned_actual_cols] = -77777.0

    ds1 = build_feature_table(df1, horizon_steps=4, experiment="B")
    ds2 = build_feature_table(df2, horizon_steps=4, experiment="B")

    pos1 = ds1.meta.index[ds1.meta["origin_start_utc"] == origin_ts][0]
    pos2 = ds2.meta.index[ds2.meta["origin_start_utc"] == origin_ts][0]
    pd.testing.assert_series_equal(ds1.X.iloc[pos1], ds2.X.iloc[pos2], check_names=False)


def test_exp_a_b_c_strict_feature_nesting() -> None:
    df = _synthetic_gold_df(n_days=12)
    ds_a = build_feature_table(df, horizon_steps=4, experiment="A")
    ds_b = build_feature_table(df, horizon_steps=4, experiment="B")
    ds_c = build_feature_table(df, horizon_steps=4, experiment="C")

    assert set(ds_a.feature_names) < set(ds_b.feature_names) < set(ds_c.feature_names)
    assert len(ds_a.X) == len(ds_b.X) == len(ds_c.X)


def test_metrics_and_bess_backtest() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    y_prob = np.array([0.85, 0.70, 0.20, 0.10, 0.90, 0.30, 0.15, 0.05])
    prices = np.array([-80.0, -40.0, 90.0, 110.0, -60.0, 70.0, 85.0, 100.0])
    onset = np.array([True, False, True, True, True, False, True, True])
    dates = pd.date_range("2026-08-01", periods=8, freq="1D").date

    m = evaluate_probabilities(
        y_true, y_prob, is_onset_eligible=onset, ref_base_rate=0.25, threshold=0.6
    )
    assert m["pr_auc"] == 1.0
    assert m["onset_pr_auc"] == 1.0
    assert m["bss"] > 0.5
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0

    bess = simulate_bess_backtest(y_prob, prices, threshold=0.6)
    # Charged on -80, -40, -60 -> (80 + 40 + 60) * 0.25 MWh = 45.0 EUR
    assert bess["total_pnl_eur"] == 45.0
    assert bess["capture_pct"] == 100.0

    best_t, curve = optimize_bess_threshold(y_prob, prices)
    assert 0.30 < best_t <= 0.70
    assert len(curve) > 10

    pt, lo, hi = day_block_bootstrap_ci(
        y_true, y_prob, dates, lambda a, b: float(np.mean((a - b) ** 2)), n_boot=50
    )
    assert lo <= pt <= hi
