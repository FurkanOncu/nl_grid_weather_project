"""Probability calibration (Uncalibrated, Platt Scaling, Isotonic) & split helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.ml.metrics import evaluate_probabilities, optimize_bess_threshold

CalibrationMethod = Literal["uncalibrated", "platt", "isotonic"]


def _to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


class ProbabilityCalibrator:
    """Unified wrapper for Uncalibrated, Platt (log-odds sigmoid), and Isotonic calibration."""

    def __init__(self, method: CalibrationMethod = "platt") -> None:
        if method not in ("uncalibrated", "platt", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method!r}")
        self.method: CalibrationMethod = method
        self._model: LogisticRegression | IsotonicRegression | None = None

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        yt = np.asarray(y_true, dtype=np.int8)

        if self.method == "platt":
            lr = LogisticRegression(C=1e6, max_iter=500)
            lr.fit(_to_logit(yp).reshape(-1, 1), yt)
            self._model = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(yp, yt)
            self._model = iso
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "uncalibrated" or self._model is None:
            return yp
        if self.method == "platt":
            assert isinstance(self._model, LogisticRegression)
            return self._model.predict_proba(_to_logit(yp).reshape(-1, 1))[:, 1]
        assert isinstance(self._model, IsotonicRegression)
        return np.asarray(self._model.transform(yp), dtype=np.float64)


@dataclass(frozen=True)
class CalibrationSelectionResult:
    """Outcome of chronological calibration comparison & BESS threshold selection on Val."""

    best_method: CalibrationMethod
    best_threshold: float
    calibrator_full_val: ProbabilityCalibrator
    comparison_df: pd.DataFrame
    threshold_curve_df: pd.DataFrame


def select_calibration_and_threshold(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    val_prices: np.ndarray,
    *,
    ref_base_rate: float,
    purge_steps: int = 192,
    fee_eur_mwh: float = 0.0,
) -> CalibrationSelectionResult:
    """Chronologically split Validation into Val-Cal (first 50%) and Val-Thresh (second 50%).

    Fits Uncalibrated / Platt / Isotonic on Val-Cal, compares Brier & Log-Loss out-of-sample
    on Val-Thresh (after a 48h purge gap), selects the winning calibration method and BESS
    profit-maximizing threshold on Val-Thresh, then refits the winning calibrator on full Val.
    """
    n = len(val_y)
    mid = n // 2
    cal_end = mid - purge_steps // 2
    thr_start = mid + purge_steps // 2

    p_cal, y_cal = val_probs[:cal_end], val_y[:cal_end]
    p_thr, y_thr, pr_thr = val_probs[thr_start:], val_y[thr_start:], val_prices[thr_start:]

    rows = []
    cal_preds_on_thr: dict[CalibrationMethod, np.ndarray] = {}
    for method in ("uncalibrated", "platt", "isotonic"):
        cal = ProbabilityCalibrator(method=method).fit(p_cal, y_cal)
        p_out = cal.transform(p_thr)
        cal_preds_on_thr[method] = p_out
        m = evaluate_probabilities(y_thr, p_out, ref_base_rate=ref_base_rate)
        rows.append({"method": method, **m})

    comp_df = pd.DataFrame(rows).sort_values("brier", ascending=True).reset_index(drop=True)
    best_method: CalibrationMethod = comp_df.loc[0, "method"]

    best_threshold, curve_df = optimize_bess_threshold(
        cal_preds_on_thr[best_method], pr_thr, fee_eur_mwh=fee_eur_mwh
    )

    # Refit winning calibrator on full Validation for final Locked Test deployment
    full_cal = ProbabilityCalibrator(method=best_method).fit(val_probs, val_y)

    return CalibrationSelectionResult(
        best_method=best_method,
        best_threshold=best_threshold,
        calibrator_full_val=full_cal,
        comparison_df=comp_df,
        threshold_curve_df=curve_df,
    )
