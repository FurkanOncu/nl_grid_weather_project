"""Unit tests for PyTorch TFT causality/forward pass and probability calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.ml.calibration import ProbabilityCalibrator, select_calibration_and_threshold
from src.ml.models_tft import (
    TemporalFusionClassifier,
    build_tft_channel_frames,
    predict_tft,
    prepare_tft_data,
    train_tft_classifier,
)
from src.ml.splits import SplitConfig


def _synthetic_gold(n_days: int = 120) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=n_days * 96, freq="15min", tz="UTC")
    rng = np.random.default_rng(77)
    n = len(ts)
    hour = ts.tz_convert("Europe/Amsterdam").hour
    surplus = np.where((hour >= 11) & (hour <= 15), -20.0, 80.0) + rng.normal(0, 45.0, n)
    return pd.DataFrame(
        {
            "start_utc": ts,
            "end_utc": ts + pd.Timedelta(minutes=15),
            "local_date": ts.tz_convert("Europe/Amsterdam").date,
            "is_dst": False,
            "surplus_price_eur_mwh": surplus,
            "shortage_price_eur_mwh": surplus + 25.0,
            "imbalance_spread_eur_mwh": np.full(n, 25.0),
            "regulation_state": np.where(surplus < 0, -1, 1),
            "y_neg_surplus": (surplus < 0).astype(np.int8),
            "coastal_wind_speed_ms": rng.uniform(2.0, 14.0, n),
            "inland_wind_speed_ms": rng.uniform(1.0, 9.0, n),
            "delta_coastal_wind_ms": rng.normal(0.0, 0.4, n),
            "national_solar_irradiance_wm2": np.where((hour >= 10) & (hour <= 16), 550.0, 5.0),
            "national_air_temp_c": rng.uniform(5.0, 22.0, n),
            "solar_actual_mw": np.where((hour >= 10) & (hour <= 16), 5000.0, 0.0),
            "wind_total_actual_mw": rng.uniform(500.0, 5000.0, n),
            "solar_forecast_mw": np.where((hour >= 10) & (hour <= 16), 5200.0, 0.0),
            "wind_onshore_forecast_mw": rng.uniform(200.0, 2500.0, n),
            "wind_offshore_forecast_mw": rng.uniform(300.0, 2500.0, n),
            "fossil_gas_forecast_mw": rng.uniform(1000.0, 4000.0, n),
        }
    )


def test_tft_exp_b_strictly_causal_windows() -> None:
    """Perturbing all non-calendar columns at >= origin_idx must NOT alter Exp B TFT inputs."""
    df1 = _synthetic_gold(n_days=20)
    df2 = df1.copy()
    origin_idx = 900
    cols = [
        "surplus_price_eur_mwh",
        "shortage_price_eur_mwh",
        "imbalance_spread_eur_mwh",
        "coastal_wind_speed_ms",
        "inland_wind_speed_ms",
        "delta_coastal_wind_ms",
        "national_solar_irradiance_wm2",
        "national_air_temp_c",
        "solar_actual_mw",
        "wind_total_actual_mw",
    ]
    df2.loc[origin_idx:, cols] = 99999.0
    df2.loc[origin_idx:, "regulation_state"] = 2
    df2.loc[origin_idx:, "y_neg_surplus"] = 1

    p1, f1 = build_tft_channel_frames(df1, experiment="B")
    p2, f2 = build_tft_channel_frames(df2, experiment="B")

    # Encoder window [origin_idx - 48 : origin_idx] ends at origin_idx - 1
    np.testing.assert_allclose(
        p1.iloc[origin_idx - 48 : origin_idx].to_numpy(),
        p2.iloc[origin_idx - 48 : origin_idx].to_numpy(),
        equal_nan=True,
    )
    # Future Exp B decoder [origin_idx + 1 : origin_idx + 5] is deterministic calendar only
    np.testing.assert_allclose(
        f1.iloc[origin_idx + 1 : origin_idx + 5].to_numpy(),
        f2.iloc[origin_idx + 1 : origin_idx + 5].to_numpy(),
    )


def test_tft_forward_vsn_weights_and_smoke_train() -> None:
    model = TemporalFusionClassifier(n_past_vars=18, n_future_vars=13, d_model=16, n_heads=2)
    xp = torch.randn(4, 16, 18)
    xf = torch.randn(4, 4, 13)
    logits, pw, fw = model(xp, xf)

    assert logits.shape == (4,)
    assert pw.shape == (4, 16, 18)
    assert fw.shape == (4, 4, 13)
    torch.testing.assert_close(pw.sum(dim=-1), torch.ones(4, 16), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fw.sum(dim=-1), torch.ones(4, 4), atol=1e-5, rtol=1e-5)

    df = _synthetic_gold(n_days=90)
    prep = prepare_tft_data(
        df,
        horizon_steps=4,
        experiment="C",
        encoder_len=16,
        split_config=SplitConfig(0.70, 0.10, 0.20, purge_hours=24),
    )
    trained, hist = train_tft_classifier(
        prep, d_model=16, n_heads=2, max_epochs=2, batch_size=256, device="cpu"
    )
    assert len(hist) == 2
    probs, past_imp, fut_imp = predict_tft(trained, prep, prep.val_idx[:64], device="cpu")
    assert probs.shape == (64,)
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert np.isclose(sum(past_imp.values()), 1.0, atol=0.01)
    assert np.isclose(sum(fut_imp.values()), 1.0, atol=0.01)


def test_calibration_and_threshold_selection() -> None:
    rng = np.random.default_rng(42)
    n = 1000
    z = rng.normal(0.0, 2.0, n)
    p_true = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n) < p_true).astype(np.int8)
    # Create overconfident uncalibrated probabilities
    p_raw = 1.0 / (1.0 + np.exp(-2.5 * z))
    prices = np.where(y == 1, -60.0, 100.0)

    for method in ("uncalibrated", "platt", "isotonic"):
        cal = ProbabilityCalibrator(method=method).fit(p_raw[:500], y[:500])
        out = cal.transform(p_raw[500:])
        assert np.all((out > 0.0) & (out < 1.0))

    res = select_calibration_and_threshold(
        p_raw, y, prices, ref_base_rate=float(y.mean()), purge_steps=20
    )
    assert res.best_method in ("platt", "isotonic")
    assert 0.45 <= res.best_threshold <= 0.80
