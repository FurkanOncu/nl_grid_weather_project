"""Leak-free feature engineering for Dutch negative-surplus price forecasting.

Supports progressive feature ablations at forecast origin `t` predicting delivery ISP `t + h`:
  * Exp A (Market + Calendar): Target calendar (t + h) + strictly settled TenneT lags (<= t - 1).
  * Exp B (+ KNMI + NED Actuals >= 24h): Adds strictly settled KNMI weather (<= t - 1) and
    NED actual generation/errors shifted >= 24h (honoring NED's ~24h publication lag).
    100% operationally leak-free with zero future information.
  * Exp C (+ NED Ex-Ante Forecasts): Adds NED generation forecasts for delivery ISP `t + h`
    and planned ramps (with optional Gaussian noise injection for Train-Serving Skew tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

ExperimentName = Literal["A", "B", "C"]
HORIZON_STEPS: dict[str, int] = {"1h": 4, "3h": 12}
ISPS_PER_DAY = 96
ISPS_PER_WEEK = 7 * ISPS_PER_DAY


@dataclass(frozen=True)
class FeatureDataset:
    """Aligned feature matrix X, binary target y, and metadata strictly aligned at origin `t`."""

    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    horizon_steps: int
    experiment: ExperimentName
    feature_names: list[str]


def _consecutive_true_streak(binary_series: pd.Series) -> pd.Series:
    """Count consecutive 1s ending at each row (resets to 0 whenever value is 0/NaN)."""
    vals = binary_series.fillna(0).to_numpy(dtype=np.int8)
    out = np.zeros(len(vals), dtype=np.int32)
    run = 0
    for i, v in enumerate(vals):
        if v == 1:
            run += 1
        else:
            run = 0
        out[i] = run
    return pd.Series(out, index=binary_series.index, dtype=np.float32)


def build_feature_table(
    df: pd.DataFrame,
    *,
    horizon_steps: int,
    experiment: ExperimentName = "C",
    forecast_noise_rel: float = 0.0,
    noise_seed: int = 42,
    allow_future_na: bool = False,
) -> FeatureDataset:
    """Construct an aligned (X, y, meta) dataset for predicting ISP `t + horizon_steps` from `t`.

    At forecast origin `t` (`start_utc[t]`):
      - ISP `t` has not finished yet, so all observed market & KNMI features use `shift(1)` or
        older (ISP `t - 1` finished exactly at `start_utc[t]`).
      - NED actuals have ~24h publication lag, so they use `shift(96)` or older.
      - Target calendar attributes for `t + h` are deterministic and known ahead of time.
    """
    if horizon_steps < 1:
        raise ValueError("horizon_steps must be >= 1.")
    if experiment not in ("A", "B", "C"):
        raise ValueError(f"experiment must be 'A', 'B', or 'C', got {experiment!r}.")

    ordered = df.sort_values("start_utc").reset_index(drop=True)
    h = horizon_steps

    # Target & evaluation metadata at delivery slot t + h (NEVER included in X)
    y_target = ordered["y_neg_surplus"].shift(-h)
    target_price = ordered["surplus_price_eur_mwh"].shift(-h)
    target_start_utc = ordered["start_utc"].shift(-h)
    target_local_date = ordered["local_date"].shift(-h)
    # Onset indicator: was the most recently settled ISP (t - 1) NOT negative?
    y_lag1 = ordered["y_neg_surplus"].shift(1)
    is_onset_eligible = y_lag1 == 0

    feats: dict[str, pd.Series] = {}

    # ------------------------------------------------------------------
    # EXP A: Deterministic Target Calendar (t + h) + Settled TenneT Lags
    # ------------------------------------------------------------------
    tgt_local_ts = target_start_utc.dt.tz_convert("Europe/Amsterdam")
    tgt_hour_frac = tgt_local_ts.dt.hour + tgt_local_ts.dt.minute / 60.0
    tgt_dow = tgt_local_ts.dt.dayofweek  # 0=Mon .. 6=Sun
    tgt_doy = tgt_local_ts.dt.dayofyear

    feats["hour_sin"] = np.sin(2.0 * np.pi * tgt_hour_frac / 24.0)
    feats["hour_cos"] = np.cos(2.0 * np.pi * tgt_hour_frac / 24.0)
    feats["dow_sin"] = np.sin(2.0 * np.pi * tgt_dow / 7.0)
    feats["dow_cos"] = np.cos(2.0 * np.pi * tgt_dow / 7.0)
    feats["doy_sin"] = np.sin(2.0 * np.pi * tgt_doy / 365.25)
    feats["doy_cos"] = np.cos(2.0 * np.pi * tgt_doy / 365.25)
    feats["target_is_weekend"] = (tgt_dow >= 5).astype(np.float32)
    feats["target_is_dst"] = ordered["is_dst"].shift(-h).astype(float)

    # Settled TenneT market lags (strictly <= t - 1)
    surplus_s1 = ordered["surplus_price_eur_mwh"].shift(1)
    shortage_s1 = ordered["shortage_price_eur_mwh"].shift(1)
    spread_s1 = ordered["imbalance_spread_eur_mwh"].shift(1)
    reg_s1 = ordered["regulation_state"].shift(1)

    feats["surplus_price_lag1"] = surplus_s1
    feats["surplus_price_lag2"] = ordered["surplus_price_eur_mwh"].shift(2)
    feats["surplus_price_lag4"] = ordered["surplus_price_eur_mwh"].shift(4)
    feats["surplus_price_lag8"] = ordered["surplus_price_eur_mwh"].shift(8)
    # Same delivery time yesterday (t + h - 96) and last week (t + h - 672), strictly < t
    lag_same_hour_24h = ISPS_PER_DAY - h
    lag_same_hour_7d = ISPS_PER_WEEK - h
    feats["surplus_price_same_hour_24h"] = ordered["surplus_price_eur_mwh"].shift(lag_same_hour_24h)
    feats["surplus_price_same_hour_7d"] = ordered["surplus_price_eur_mwh"].shift(lag_same_hour_7d)

    feats["shortage_price_lag1"] = shortage_s1
    feats["imbalance_spread_lag1"] = spread_s1
    feats["reg_state_lag1"] = reg_s1
    feats["is_dual_pricing_lag1"] = (reg_s1 == 2).astype(np.float32)

    feats["y_neg_lag1"] = y_lag1
    feats["y_neg_lag2"] = ordered["y_neg_surplus"].shift(2)
    feats["y_neg_lag4"] = ordered["y_neg_surplus"].shift(4)
    feats["y_neg_same_hour_24h"] = ordered["y_neg_surplus"].shift(lag_same_hour_24h)
    feats["y_neg_same_hour_7d"] = ordered["y_neg_surplus"].shift(lag_same_hour_7d)
    feats["neg_streak_len_lag1"] = _consecutive_true_streak(y_lag1)

    # Strictly causal rolling statistics ending at t - 1
    feats["surplus_roll_mean_1h"] = surplus_s1.rolling(4, min_periods=2).mean()
    feats["surplus_roll_std_1h"] = surplus_s1.rolling(4, min_periods=2).std()
    feats["surplus_roll_min_1h"] = surplus_s1.rolling(4, min_periods=2).min()
    feats["surplus_roll_mean_4h"] = surplus_s1.rolling(16, min_periods=4).mean()
    feats["surplus_roll_std_4h"] = surplus_s1.rolling(16, min_periods=4).std()
    feats["surplus_roll_min_4h"] = surplus_s1.rolling(16, min_periods=4).min()
    feats["neg_rate_roll_4h"] = y_lag1.rolling(16, min_periods=4).mean()
    feats["neg_rate_roll_24h"] = y_lag1.rolling(96, min_periods=24).mean()
    feats["surplus_diff_1h"] = surplus_s1 - ordered["surplus_price_eur_mwh"].shift(5)

    # ------------------------------------------------------------------
    # EXP B: + Settled KNMI Weather (<= t - 1) + NED Actuals (>= 24h lag)
    # ------------------------------------------------------------------
    if experiment in ("B", "C"):
        cw_s1 = ordered["coastal_wind_speed_ms"].shift(1)
        iw_s1 = ordered["inland_wind_speed_ms"].shift(1)
        nw_s1 = ordered["national_wind_speed_ms"].shift(1)
        sol_s1 = ordered["national_solar_irradiance_wm2"].shift(1)
        tmp_s1 = ordered["national_air_temp_c"].shift(1)

        feats["coastal_wind_lag1"] = cw_s1
        feats["inland_wind_lag1"] = iw_s1
        feats["national_wind_lag1"] = nw_s1
        feats["wind_grad_coastal_inland_lag1"] = cw_s1 - iw_s1
        feats["delta_coastal_wind_lag1"] = ordered["delta_coastal_wind_ms"].shift(1)
        feats["coastal_wind_diff_1h"] = cw_s1 - ordered["coastal_wind_speed_ms"].shift(5)
        feats["coastal_wind_roll_mean_3h"] = cw_s1.rolling(12, min_periods=4).mean()
        feats["coastal_wind_roll_std_3h"] = cw_s1.rolling(12, min_periods=4).std()

        feats["solar_irr_lag1"] = sol_s1
        feats["solar_irr_diff_1h"] = sol_s1 - ordered["national_solar_irradiance_wm2"].shift(5)
        feats["solar_irr_roll_mean_3h"] = sol_s1.rolling(12, min_periods=4).mean()

        feats["air_temp_lag1"] = tmp_s1
        feats["air_temp_diff_24h"] = tmp_s1 - ordered["national_air_temp_c"].shift(97)

        # NED Actuals strictly >= 24h old (shift(96) = 24h before t; honors +23.95h pub lag)
        feats["solar_actual_mw_lag24h"] = ordered["solar_actual_mw"].shift(ISPS_PER_DAY)
        feats["wind_total_actual_mw_lag24h"] = ordered["wind_total_actual_mw"].shift(ISPS_PER_DAY)
        feats["fossil_gas_actual_mw_lag24h"] = ordered["fossil_gas_actual_mw"].shift(ISPS_PER_DAY)
        feats["total_ren_actual_mw_lag24h"] = ordered["total_renewable_actual_mw"].shift(
            ISPS_PER_DAY
        )
        feats["wind_err_mw_lag24h"] = ordered["wind_total_forecast_error_mw"].shift(ISPS_PER_DAY)
        feats["solar_err_mw_lag24h"] = ordered["solar_forecast_error_mw"].shift(ISPS_PER_DAY)

    # ------------------------------------------------------------------
    # EXP C: + Ex-Ante NED Generation Forecasts for Delivery ISP `t + h`
    # ------------------------------------------------------------------
    if experiment == "C":
        rng = np.random.default_rng(noise_seed)

        def _maybe_jitter(series: pd.Series) -> pd.Series:
            if forecast_noise_rel <= 0.0:
                return series
            scale = 1.0 + rng.normal(0.0, forecast_noise_rel, size=len(series))
            return (series * np.clip(scale, 0.25, 2.0)).clip(lower=0.0)

        sol_f = _maybe_jitter(ordered["solar_forecast_mw"].shift(-h))
        won_f = _maybe_jitter(ordered["wind_onshore_forecast_mw"].shift(-h))
        woff_f = _maybe_jitter(ordered["wind_offshore_forecast_mw"].shift(-h))
        wtot_f = won_f + woff_f
        gas_f = _maybe_jitter(ordered["fossil_gas_forecast_mw"].shift(-h))
        ren_f = sol_f + wtot_f

        feats["target_solar_fcst_mw"] = sol_f
        feats["target_wind_onshore_fcst_mw"] = won_f
        feats["target_wind_offshore_fcst_mw"] = woff_f
        feats["target_wind_total_fcst_mw"] = wtot_f
        feats["target_fossil_gas_fcst_mw"] = gas_f
        feats["target_fossil_gas_fcst_isna"] = gas_f.isna().astype(np.float32)
        feats["target_total_ren_fcst_mw"] = ren_f
        feats["target_ren_share_fcst"] = ren_f / (ren_f + gas_f.fillna(0.0) + 1.0)

        # Planned forecast ramps heading into delivery slot t + h
        sol_f_prev1h = (
            ordered["solar_forecast_mw"].shift(-(h - 4))
            if h > 4
            else ordered["solar_forecast_mw"].shift(4 - h)
        )
        wtot_f_prev1h = (
            ordered["wind_total_forecast_mw"].shift(-(h - 4))
            if h > 4
            else ordered["wind_total_forecast_mw"].shift(4 - h)
        )
        ren_f_prev3h = (
            ordered["solar_forecast_mw"].shift(-(h - 12))
            + ordered["wind_total_forecast_mw"].shift(-(h - 12))
            if h > 12
            else ordered["solar_forecast_mw"].shift(12 - h)
            + ordered["wind_total_forecast_mw"].shift(12 - h)
        )

        feats["target_solar_fcst_ramp_1h"] = sol_f - sol_f_prev1h
        feats["target_wind_fcst_ramp_1h"] = wtot_f - wtot_f_prev1h
        feats["target_ren_fcst_ramp_3h"] = ren_f - ren_f_prev3h

        feats["target_solar_x_weekend"] = sol_f * feats["target_is_weekend"]
        feats["target_ren_x_weekend"] = ren_f * feats["target_is_weekend"]
        feats["target_ren_vs_24h_ago"] = ren_f - feats["total_ren_actual_mw_lag24h"]

    X_df = pd.DataFrame(feats, index=ordered.index)
    meta_df = pd.DataFrame(
        {
            "origin_start_utc": ordered["start_utc"],
            "target_start_utc": target_start_utc,
            "target_local_date": target_local_date,
            "target_surplus_price_eur_mwh": target_price,
            "is_onset_eligible": is_onset_eligible,
        },
        index=ordered.index,
    )

    # Drop leading rows without 7d history and (during training) trailing rows without future target
    if allow_future_na:
        valid_mask = target_start_utc.notna() & X_df["surplus_price_same_hour_7d"].notna()
        y_clean = y_target.loc[valid_mask].fillna(-1).astype(np.int8).reset_index(drop=True)
    else:
        valid_mask = y_target.notna() & X_df["surplus_price_same_hour_7d"].notna()
        y_clean = y_target.loc[valid_mask].astype(np.int8).reset_index(drop=True)
    X_clean = X_df.loc[valid_mask].reset_index(drop=True)
    meta_clean = meta_df.loc[valid_mask].reset_index(drop=True)

    return FeatureDataset(
        X=X_clean,
        y=y_clean,
        meta=meta_clean,
        horizon_steps=h,
        experiment=experiment,
        feature_names=list(X_clean.columns),
    )
