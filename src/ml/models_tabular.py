"""Tabular baselines (Base Rate, Persistence, Lookup, Logistic Regression) and XGBoost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.ml.features import ExperimentName, FeatureDataset, build_feature_table
from src.ml.metrics import evaluate_probabilities
from src.ml.splits import SplitConfig, make_expanding_cv_splits, make_oot_split


@dataclass(frozen=True)
class AlignedSplits:
    """Strictly aligned Train / Val / Test feature datasets sharing one causal feature spine."""

    train: FeatureDataset
    val: FeatureDataset
    test: FeatureDataset
    horizon_steps: int
    experiment: ExperimentName


def _slice_dataset(ds: FeatureDataset, mask: pd.Series) -> FeatureDataset:
    return FeatureDataset(
        X=ds.X.loc[mask].reset_index(drop=True),
        y=ds.y.loc[mask].reset_index(drop=True),
        meta=ds.meta.loc[mask].reset_index(drop=True),
        horizon_steps=ds.horizon_steps,
        experiment=ds.experiment,
        feature_names=ds.feature_names,
    )


def prepare_aligned_splits(
    df_all: pd.DataFrame,
    *,
    horizon_steps: int,
    experiment: ExperimentName = "C",
    split_config: SplitConfig | None = None,
    train_forecast_noise_rel: float = 0.0,
    noise_seed: int = 42,
) -> AlignedSplits:
    """Build strictly causal features and slice cleanly into locked OOT Train / Val / Test.

    Both `origin_start_utc` and `target_start_utc` are enforced to fall strictly inside each
    split's chronological bounds so no target near a boundary ever peeks into a purge gap.
    Forecast noise injection (if > 0) is applied ONLY to Train.
    """
    oot = make_oot_split(df_all, split_config)
    ds_clean = build_feature_table(
        df_all,
        horizon_steps=horizon_steps,
        experiment=experiment,
        forecast_noise_rel=0.0,
    )

    t_start, t_end = oot.train["start_utc"].min(), oot.train["start_utc"].max()
    v_start, v_end = oot.val["start_utc"].min(), oot.val["start_utc"].max()
    te_start, te_end = oot.test["start_utc"].min(), oot.test["start_utc"].max()

    def _mask(ds: FeatureDataset, s: pd.Timestamp, e: pd.Timestamp) -> pd.Series:
        return (ds.meta["origin_start_utc"] >= s) & (ds.meta["target_start_utc"] <= e)

    if train_forecast_noise_rel > 0.0 and experiment == "C":
        ds_noisy = build_feature_table(
            df_all,
            horizon_steps=horizon_steps,
            experiment=experiment,
            forecast_noise_rel=train_forecast_noise_rel,
            noise_seed=noise_seed,
        )
        train_ds = _slice_dataset(ds_noisy, _mask(ds_noisy, t_start, t_end))
    else:
        train_ds = _slice_dataset(ds_clean, _mask(ds_clean, t_start, t_end))

    val_ds = _slice_dataset(ds_clean, _mask(ds_clean, v_start, v_end))
    test_ds = _slice_dataset(ds_clean, _mask(ds_clean, te_start, te_end))

    assert train_ds.meta["target_start_utc"].max() < val_ds.meta["origin_start_utc"].min()
    assert val_ds.meta["target_start_utc"].max() < test_ds.meta["origin_start_utc"].min()

    return AlignedSplits(
        train=train_ds,
        val=val_ds,
        test=test_ds,
        horizon_steps=horizon_steps,
        experiment=experiment,
    )


def predict_base_rate(y_train: pd.Series, n_pred: int) -> np.ndarray:
    """Always predict the historical positive class rate from Train."""
    return np.full(n_pred, float(y_train.mean()), dtype=np.float64)


def predict_persistence(X_eval: pd.DataFrame) -> np.ndarray:
    """Naive persistence: predict 1.0 if the most recently settled ISP was negative, else 0.0."""
    return X_eval["y_neg_lag1"].fillna(0.0).to_numpy(dtype=np.float64)


def predict_hour_weekend_lookup(
    train_ds: FeatureDataset,
    eval_ds: FeatureDataset,
) -> np.ndarray:
    """Empirical negative-price probability per (target_hour, is_weekend) fitted on Train."""
    tr_hour = train_ds.meta["target_start_utc"].dt.tz_convert("Europe/Amsterdam").dt.hour
    tr_wknd = train_ds.X["target_is_weekend"].astype(int)
    table = (
        pd.DataFrame({"h": tr_hour, "w": tr_wknd, "y": train_ds.y})
        .groupby(["h", "w"])["y"]
        .mean()
    )
    fallback = float(train_ds.y.mean())

    ev_hour = eval_ds.meta["target_start_utc"].dt.tz_convert("Europe/Amsterdam").dt.hour
    ev_wknd = eval_ds.X["target_is_weekend"].astype(int)
    keys = list(zip(ev_hour, ev_wknd, strict=True))
    return np.array([float(table.get(k, fallback)) for k in keys], dtype=np.float64)


def build_logistic_pipeline(
    *,
    c_reg: float = 0.5,
    class_weight: str | None = None,
) -> Pipeline:
    """Standardized median-imputed L2 Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=c_reg,
                    class_weight=class_weight,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_xgb_classifier(
    *,
    n_estimators: int = 500,
    max_depth: int = 5,
    learning_rate: float = 0.03,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    min_child_weight: float = 10.0,
    reg_lambda: float = 2.0,
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
    n_jobs: int = -1,
) -> XGBClassifier:
    """Configured histogram XGBoost classifier for tabular time-series classification."""
    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
    )


def evaluate_expanding_cv(
    train_ds: FeatureDataset,
    model_factory: Any,
    *,
    n_splits: int = 5,
    val_days: int = 28,
    purge_hours: int = 48,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run expanding-window temporal CV strictly inside `train_ds`."""
    folds = make_expanding_cv_splits(
        train_ds.X, n_splits=n_splits, val_days=val_days, purge_hours=purge_hours
    )
    fold_rows = []
    for fold_id, (tr_idx, va_idx) in enumerate(folds, 1):
        X_tr, y_tr = train_ds.X.iloc[tr_idx], train_ds.y.iloc[tr_idx]
        X_va, y_va = train_ds.X.iloc[va_idx], train_ds.y.iloc[va_idx]
        onset_va = train_ds.meta["is_onset_eligible"].iloc[va_idx]

        model = model_factory()
        model.fit(X_tr, y_tr)
        prob_va = model.predict_proba(X_va)[:, 1]
        metrics = evaluate_probabilities(
            y_va,
            prob_va,
            is_onset_eligible=onset_va,
            ref_base_rate=float(y_tr.mean()),
        )
        metrics["fold"] = fold_id
        metrics["val_pos"] = int(y_va.sum())
        fold_rows.append(metrics)

    fold_df = pd.DataFrame(fold_rows)
    mean_summary = {
        "cv_pr_auc": round(float(fold_df["pr_auc"].mean()), 4),
        "cv_onset_pr_auc": round(float(fold_df["onset_pr_auc"].mean()), 4),
        "cv_roc_auc": round(float(fold_df["roc_auc"].mean()), 4),
        "cv_brier": round(float(fold_df["brier"].mean()), 5),
        "cv_bss": round(float(fold_df["bss"].mean()), 4),
        "cv_log_loss": round(float(fold_df["log_loss"].mean()), 4),
    }
    return fold_df, mean_summary
