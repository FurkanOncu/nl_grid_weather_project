"""Standard probabilistic evaluation metrics, day-block bootstrap CIs, and BESS backtesting."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_probabilities(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    is_onset_eligible: np.ndarray | pd.Series | None = None,
    ref_base_rate: float | None = None,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute discrimination, probability calibration, onset, and threshold metrics."""
    yt = np.asarray(y_true, dtype=np.int8)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_hat = (yp >= threshold).astype(np.int8)

    brier = float(brier_score_loss(yt, yp))
    p_ref = float(yt.mean()) if ref_base_rate is None else float(ref_base_rate)
    brier_ref = float(np.mean((yt - p_ref) ** 2))
    bss = 1.0 - (brier / brier_ref) if brier_ref > 0 else 0.0

    pr_auc = float(average_precision_score(yt, yp)) if yt.sum() > 0 else float("nan")
    roc_auc = float(roc_auc_score(yt, yp)) if 0 < yt.sum() < len(yt) else float("nan")

    onset_pr_auc = float("nan")
    if is_onset_eligible is not None:
        mask = np.asarray(is_onset_eligible, dtype=bool)
        if mask.any() and yt[mask].sum() > 0:
            onset_pr_auc = float(average_precision_score(yt[mask], yp[mask]))

    return {
        "pr_auc": round(pr_auc, 4),
        "onset_pr_auc": round(onset_pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "brier": round(brier, 5),
        "bss": round(bss, 4),
        "log_loss": round(float(log_loss(yt, yp, labels=[0, 1])), 4),
        "precision": round(float(precision_score(yt, y_hat, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, y_hat, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, y_hat, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(yt, y_hat)), 4),
        "alert_rate": round(float(y_hat.mean()), 4),
    }


def day_block_bootstrap_ci(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    dates: np.ndarray | pd.Series,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 400,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute point estimate and (low, high) CI via day-block bootstrapping."""
    yt = np.asarray(y_true, dtype=np.int8)
    yp = np.asarray(y_prob, dtype=np.float64)
    day_series = pd.Series(dates).reset_index(drop=True)

    point = float(metric_fn(yt, yp))
    day_groups = [idx.to_numpy() for _, idx in day_series.groupby(day_series).groups.items()]
    n_days = len(day_groups)

    rng = np.random.default_rng(seed)
    boot_vals = []
    for _ in range(n_boot):
        chosen_days = rng.integers(0, n_days, size=n_days)
        idx = np.concatenate([day_groups[d] for d in chosen_days])
        y_b = yt[idx]
        if y_b.sum() == 0 or y_b.sum() == len(y_b):
            continue
        boot_vals.append(float(metric_fn(y_b, yp[idx])))

    low = float(np.quantile(boot_vals, alpha / 2.0))
    high = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))
    return round(point, 4), round(low, 4), round(high, 4)


def simulate_bess_backtest(
    y_prob: np.ndarray | pd.Series,
    target_surplus_price: np.ndarray | pd.Series,
    *,
    threshold: float,
    power_mw: float = 1.0,
    fee_eur_mwh: float = 0.0,
) -> dict[str, float]:
    """Simulate a 1 MW BESS charging whenever predicted P(surplus < 0) >= threshold.

    Each 15-min ISP charges `0.25 * power_mw` MWh.
      - When `target_surplus_price < 0`, the battery is PAID to charge (`pnl > 0`).
      - When `target_surplus_price >= 0`, charging incurs an immediate cost (`pnl <= 0`).
    """
    yp = np.asarray(y_prob, dtype=np.float64)
    prices = np.asarray(target_surplus_price, dtype=np.float64)
    charge = yp >= threshold
    mwh_per_isp = 0.25 * power_mw

    pnl_per_isp = np.where(charge, (-prices - fee_eur_mwh) * mwh_per_isp, 0.0)
    total_pnl = float(pnl_per_isp.sum())

    # Perfect foresight upper bound: charge only when (-price - fee) > 0
    oracle_pnl = float(np.maximum((-prices - fee_eur_mwh) * mwh_per_isp, 0.0).sum())

    cum_pnl = np.cumsum(pnl_per_isp)
    running_peak = np.maximum.accumulate(np.r_[0.0, cum_pnl])[1:]
    max_drawdown = float(np.min(cum_pnl - running_peak)) if len(cum_pnl) else 0.0

    n_charged = int(charge.sum())
    charged_mwh = n_charged * mwh_per_isp
    hit_rate = float((prices[charge] < 0).mean() * 100.0) if n_charged > 0 else 0.0
    avg_eur_mwh = total_pnl / charged_mwh if charged_mwh > 0 else 0.0
    capture_pct = (100.0 * total_pnl / oracle_pnl) if oracle_pnl > 0 else 0.0

    return {
        "threshold": round(float(threshold), 3),
        "total_pnl_eur": round(total_pnl, 2),
        "oracle_pnl_eur": round(oracle_pnl, 2),
        "capture_pct": round(capture_pct, 2),
        "avg_eur_per_mwh": round(avg_eur_mwh, 2),
        "n_charged_isps": n_charged,
        "charged_mwh": round(charged_mwh, 2),
        "hit_rate_pct": round(hit_rate, 2),
        "max_drawdown_eur": round(max_drawdown, 2),
    }


def optimize_bess_threshold(
    y_prob_val: np.ndarray | pd.Series,
    target_surplus_price_val: np.ndarray | pd.Series,
    *,
    grid: np.ndarray | None = None,
    fee_eur_mwh: float = 0.0,
) -> tuple[float, pd.DataFrame]:
    """Select the BESS profit-maximizing probability threshold strictly on Validation."""
    thresholds = grid if grid is not None else np.linspace(0.15, 0.90, 76)
    records = [
        simulate_bess_backtest(
            y_prob_val, target_surplus_price_val, threshold=float(t), fee_eur_mwh=fee_eur_mwh
        )
        for t in thresholds
    ]
    curve_df = pd.DataFrame(records)
    best_row = curve_df.loc[curve_df["total_pnl_eur"].idxmax()]
    return float(best_row["threshold"]), curve_df
