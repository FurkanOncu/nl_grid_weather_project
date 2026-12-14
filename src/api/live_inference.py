"""Live 15-minute alignment, cached API fetching, and XGBoost inference engine.

Reuses `src.ml.features.build_feature_table` identically to training so there is zero
feature-engineering drift between offline evaluation and live Render production.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from src.clients.knmi import KnmiClient
from src.clients.ned import NedClient
from src.clients.tennet import TennetClient
from src.config import Settings
from src.ml.features import build_feature_table

AMSTERDAM_TZ = ZoneInfo("Europe/Amsterdam")
NED_TYPE_MAP = {1: "wind_onshore", 2: "solar", 17: "wind_offshore", 18: "fossil_gas"}
NED_CLASS_MAP = {1: "forecast", 2: "actual"}


def _risk_band(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "HIGH"
    if prob >= threshold * 0.50:
        return "MODERATE"
    return "LOW"


def align_raw_to_gold_15m(
    tennet_rows: list[dict[str, Any]],
    ned_rows: list[dict[str, Any]],
    knmi_rows: list[dict[str, Any]],
    *,
    future_hours: int = 4,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Align raw TenneT, NED.nl, and KNMI API rows in memory to the Gold 15-min schema.

    Returns:
      - `gold_df`: Continuous 15-minute DataFrame from earliest settled TenneT ISP through
        `latest_settled_start + future_hours` (future rows carry calendar + live NED forecasts).
      - `latest_settled_utc`: Start timestamp (UTC) of the most recently settled TenneT ISP.
    """
    if not tennet_rows:
        raise ValueError("TenneT returned zero settlement-price rows.")

    # 1. TenneT cleaning & DST-safe UTC timestamp derivation (matches silver.stg_tennet_prices)
    tdf = pd.DataFrame(tennet_rows)
    for col in ("shortage", "surplus", "dispatch_up", "dispatch_down"):
        tdf[col] = pd.to_numeric(tdf[col], errors="coerce")
    tdf["isp_number"] = pd.to_numeric(tdf["isp"], errors="raise").astype(int)
    local_day = pd.to_datetime(tdf["time_interval_start_local"].str.slice(0, 10))
    local_midnight_utc = local_day.dt.tz_localize("Europe/Amsterdam").dt.tz_convert("UTC")
    tdf["start_utc"] = local_midnight_utc + pd.to_timedelta(
        (tdf["isp_number"] - 1) * 15, unit="m"
    )
    tdf = (
        tdf.drop_duplicates(subset=["start_utc"], keep="last")
        .sort_values("start_utc")
        .reset_index(drop=True)
    )
    tdf = tdf.dropna(subset=["surplus", "shortage"])
    latest_settled_utc: pd.Timestamp = tdf["start_utc"].max()
    earliest_utc: pd.Timestamp = tdf["start_utc"].min()

    # Build continuous 15m spine extending +future_hours past latest_settled_utc
    spine_end = latest_settled_utc + pd.Timedelta(hours=future_hours)
    spine = pd.DataFrame(
        {"start_utc": pd.date_range(earliest_utc, spine_end, freq="15min", tz="UTC")}
    )
    spine["end_utc"] = spine["start_utc"] + pd.Timedelta(minutes=15)
    local_ts = spine["start_utc"].dt.tz_convert(AMSTERDAM_TZ)
    spine["local_date"] = local_ts.dt.date
    spine["is_dst"] = local_ts.apply(lambda dt: bool(dt.dst() and dt.dst().total_seconds() > 0))

    # Join TenneT settled prices onto spine
    t_join = pd.DataFrame(
        {
            "start_utc": tdf["start_utc"],
            "shortage_price_eur_mwh": tdf["shortage"].astype(float),
            "surplus_price_eur_mwh": tdf["surplus"].astype(float),
            "imbalance_spread_eur_mwh": (tdf["shortage"] - tdf["surplus"]).astype(float),
            "regulation_state": pd.to_numeric(tdf["regulation_state"], errors="coerce").astype(
                float
            ),
            "y_neg_surplus": (tdf["surplus"] < 0.0).astype(float),
        }
    )
    gold = spine.merge(t_join, on="start_utc", how="left")

    # 2. NED.nl cleaning & exact 10m -> 15m alignment (5-min split -> 15-min mean MW)
    ned_cols = [
        "solar_actual_mw",
        "wind_onshore_actual_mw",
        "wind_offshore_actual_mw",
        "fossil_gas_actual_mw",
        "solar_forecast_mw",
        "wind_onshore_forecast_mw",
        "wind_offshore_forecast_mw",
        "fossil_gas_forecast_mw",
    ]
    if ned_rows:
        ndf = pd.DataFrame(ned_rows)
        ndf["type_id"] = ndf["type_uri"].str.split("/").str[-1].astype(int)
        ndf["class_id"] = ndf["classification_uri"].str.split("/").str[-1].astype(int)
        ndf["fuel"] = ndf["type_id"].map(NED_TYPE_MAP)
        ndf["cls"] = ndf["class_id"].map(NED_CLASS_MAP)
        ndf["validfrom_utc"] = pd.to_datetime(ndf["validfrom"], utc=True)
        ndf["lastupdate_utc"] = pd.to_datetime(ndf["lastupdate"], utc=True)
        ndf["capacity_mw"] = pd.to_numeric(ndf["capacity"], errors="coerce") / 1000.0
        ndf = (
            ndf.dropna(subset=["fuel", "cls"])
            .sort_values("lastupdate_utc")
            .drop_duplicates(subset=["validfrom_utc", "type_id", "class_id"], keep="last")
        )
        ndf["col_name"] = ndf["fuel"] + "_" + ndf["cls"] + "_mw"

        # 10-min renewables -> split into two 5-min slots, floor to 15m, average MW
        ren = ndf[ndf["fuel"] != "fossil_gas"]
        parts = []
        if not ren.empty:
            h1 = ren[["validfrom_utc", "col_name", "capacity_mw"]].copy()
            h1["start_utc"] = h1["validfrom_utc"].dt.floor("15min")
            h2 = ren[["validfrom_utc", "col_name", "capacity_mw"]].copy()
            h2["start_utc"] = (h2["validfrom_utc"] + pd.Timedelta(minutes=5)).dt.floor("15min")
            ren_15 = (
                pd.concat([h1, h2], ignore_index=True)
                .groupby(["start_utc", "col_name"], as_index=False)["capacity_mw"]
                .mean()
            )
            parts.append(ren_15)

        gas = ndf[ndf["fuel"] == "fossil_gas"]
        if not gas.empty:
            gas_15 = gas[["validfrom_utc", "col_name", "capacity_mw"]].rename(
                columns={"validfrom_utc": "start_utc"}
            )
            parts.append(gas_15)

        if parts:
            ned_piv = (
                pd.concat(parts, ignore_index=True)
                .pivot_table(
                    index="start_utc", columns="col_name", values="capacity_mw", aggfunc="mean"
                )
                .reset_index()
            )
            gold = gold.merge(ned_piv, on="start_utc", how="left")

    for c in ned_cols:
        if c not in gold.columns:
            gold[c] = np.nan

    gold["wind_total_actual_mw"] = gold["wind_onshore_actual_mw"] + gold["wind_offshore_actual_mw"]
    gold["wind_total_forecast_mw"] = (
        gold["wind_onshore_forecast_mw"] + gold["wind_offshore_forecast_mw"]
    )
    gold["total_renewable_actual_mw"] = gold["solar_actual_mw"] + gold["wind_total_actual_mw"]
    gold["wind_total_forecast_error_mw"] = (
        gold["wind_total_actual_mw"] - gold["wind_total_forecast_mw"]
    )
    gold["solar_forecast_error_mw"] = gold["solar_actual_mw"] - gold["solar_forecast_mw"]

    # 3. KNMI 10m weather -> clamp nighttime qg < 0, 5m split -> 15m coastal/inland/national means
    knmi_out_cols = [
        "coastal_wind_speed_ms",
        "inland_wind_speed_ms",
        "national_wind_speed_ms",
        "national_solar_irradiance_wm2",
        "national_air_temp_c",
    ]
    if knmi_rows:
        kdf = pd.DataFrame(knmi_rows)
        kdf["validto_utc"] = pd.to_datetime(kdf["timestamp_utc"], utc=True)
        kdf["validfrom_utc"] = kdf["validto_utc"] - pd.Timedelta(minutes=10)
        kdf["ff"] = pd.to_numeric(kdf["ff"], errors="coerce")
        kdf["qg"] = pd.to_numeric(kdf["qg"], errors="coerce").clip(lower=0.0)
        kdf["ta"] = pd.to_numeric(kdf["ta"], errors="coerce")
        kdf = kdf.drop_duplicates(subset=["station_id", "validfrom_utc"], keep="last")

        # Expand 10m -> two 5m halves and floor to 15m
        kh1 = kdf[["validfrom_utc", "is_coastal", "ff", "qg", "ta"]].copy()
        kh1["start_utc"] = kh1["validfrom_utc"].dt.floor("15min")
        kh2 = kdf[["validfrom_utc", "is_coastal", "ff", "qg", "ta"]].copy()
        kh2["start_utc"] = (kh2["validfrom_utc"] + pd.Timedelta(minutes=5)).dt.floor("15min")
        k5 = pd.concat([kh1, kh2], ignore_index=True)

        nat = k5.groupby("start_utc", as_index=False).agg(
            national_wind_speed_ms=("ff", "mean"),
            national_solar_irradiance_wm2=("qg", "mean"),
            national_air_temp_c=("ta", "mean"),
        )
        coastal = (
            k5[k5["is_coastal"].eq(True)]
            .groupby("start_utc", as_index=False)["ff"]
            .mean()
            .rename(columns={"ff": "coastal_wind_speed_ms"})
        )
        inland = (
            k5[k5["is_coastal"].eq(False)]
            .groupby("start_utc", as_index=False)["ff"]
            .mean()
            .rename(columns={"ff": "inland_wind_speed_ms"})
        )
        k_agg = nat.merge(coastal, on="start_utc", how="left").merge(
            inland, on="start_utc", how="left"
        )
        gold = gold.merge(k_agg, on="start_utc", how="left")

    for c in knmi_out_cols:
        if c not in gold.columns:
            gold[c] = np.nan

    # Fill tiny trailing KNMI reporting gap (<= 30m) by forward-fill only (strictly causal)
    for c in knmi_out_cols:
        gold[c] = gold[c].ffill(limit=2)
    gold["delta_coastal_wind_ms"] = gold["coastal_wind_speed_ms"].diff()

    return gold, latest_settled_utc


class LiveGridForecaster:
    """Loads frozen winning XGBoost models and serves cached live + manual predictions."""

    def __init__(
        self,
        *,
        models_dir: Path | str = "models",
        cache_ttl_seconds: int = 900,
        settings: Settings | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.cache_ttl_seconds = cache_ttl_seconds
        self._settings = settings

        self.model_1h = joblib.load(self.models_dir / "xgb_1h_expB.joblib")
        self.model_3h = joblib.load(self.models_dir / "xgb_3h_expC.joblib")
        self.calibrators = joblib.load(self.models_dir / "calibrators.joblib")
        self.cal_summary = json.loads(
            (self.models_dir / "calibration_summary.json").read_text(encoding="utf-8")
        )
        results_path = self.models_dir / "final_test_results.json"
        self.final_results = (
            json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
        )

        self.threshold_1h = float(self.cal_summary["1h_xgb_expB"]["best_bess_threshold"])
        self.threshold_3h = float(self.cal_summary["3h_xgb_expC"]["best_bess_threshold"])
        self.features_1h = list(self.model_1h.feature_names_in_)
        self.features_3h = list(self.model_3h.feature_names_in_)

        self._cache_payload: dict[str, Any] | None = None
        self._cache_expires_at: float = 0.0

    def health_info(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "models": {
                "1h": {
                    "artifact": "xgb_1h_expB.joblib",
                    "experiment": "Exp B (100% live-clean)",
                    "n_features": len(self.features_1h),
                    "bess_threshold": self.threshold_1h,
                },
                "3h": {
                    "artifact": "xgb_3h_expC.joblib",
                    "experiment": "Exp C (+ live NED forecasts)",
                    "n_features": len(self.features_3h),
                    "bess_threshold": self.threshold_3h,
                },
            },
            "cache_ttl_seconds": self.cache_ttl_seconds,
        }

    def predict_from_gold_frame(
        self,
        gold_df: pd.DataFrame,
        latest_settled_utc: pd.Timestamp,
        *,
        cached: bool = False,
    ) -> dict[str, Any]:
        """Score both winning models at the live origin `latest_settled_utc + 15m`."""
        origin_utc = latest_settled_utc + pd.Timedelta(minutes=15)

        ds_1h = build_feature_table(
            gold_df, horizon_steps=4, experiment="B", allow_future_na=True
        )
        ds_3h = build_feature_table(
            gold_df, horizon_steps=12, experiment="C", allow_future_na=True
        )

        idx_1h = ds_1h.meta.index[ds_1h.meta["origin_start_utc"] == origin_utc]
        idx_3h = ds_3h.meta.index[ds_3h.meta["origin_start_utc"] == origin_utc]
        if len(idx_1h) == 0 or len(idx_3h) == 0:
            raise ValueError(
                f"Insufficient 7-day history to build features at live origin {origin_utc}."
            )

        X1 = ds_1h.X.loc[[idx_1h[0]], self.features_1h]
        X3 = ds_3h.X.loc[[idx_3h[0]], self.features_3h]

        raw_p1 = float(self.model_1h.predict_proba(X1)[0, 1])
        raw_p3 = float(self.model_3h.predict_proba(X3)[0, 1])
        p1 = float(self.calibrators["1h_xgb_expB"].transform(np.array([raw_p1]))[0])
        p3 = float(self.calibrators["3h_xgb_expC"].transform(np.array([raw_p3]))[0])

        tgt_1h_utc = ds_1h.meta.loc[idx_1h[0], "target_start_utc"]
        tgt_3h_utc = ds_3h.meta.loc[idx_3h[0], "target_start_utc"]

        def _clean(val: Any) -> float | None:
            if val is None or pd.isna(val):
                return None
            return round(float(val), 2)

        row_1h = X1.iloc[0]
        row_3h = X3.iloc[0]

        return {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "cached": cached,
            "latest_settled_isp_utc": latest_settled_utc.isoformat(),
            "origin_utc": origin_utc.isoformat(),
            "horizon_1h": {
                "target_start_utc": tgt_1h_utc.isoformat(),
                "target_local_amsterdam": tgt_1h_utc.tz_convert(AMSTERDAM_TZ).strftime(
                    "%Y-%m-%d %H:%M %Z"
                ),
                "model": "XGBoost Tuned (Exp B — 100% live-clean)",
                "prob_neg_surplus": round(p1, 4),
                "prob_pct": round(100.0 * p1, 2),
                "bess_threshold": self.threshold_1h,
                "bess_action": "CHARGE" if p1 >= self.threshold_1h else "HOLD",
                "risk_level": _risk_band(p1, self.threshold_1h),
            },
            "horizon_3h": {
                "target_start_utc": tgt_3h_utc.isoformat(),
                "target_local_amsterdam": tgt_3h_utc.tz_convert(AMSTERDAM_TZ).strftime(
                    "%Y-%m-%d %H:%M %Z"
                ),
                "model": "XGBoost Tuned (Exp C — + live NED forecasts)",
                "prob_neg_surplus": round(p3, 4),
                "prob_pct": round(100.0 * p3, 2),
                "bess_threshold": self.threshold_3h,
                "bess_action": "CHARGE" if p3 >= self.threshold_3h else "HOLD",
                "risk_level": _risk_band(p3, self.threshold_3h),
            },
            "live_context": {
                "latest_surplus_eur_mwh": _clean(row_1h["surplus_price_lag1"]),
                "latest_shortage_eur_mwh": _clean(row_1h["shortage_price_lag1"]),
                "latest_regulation_state": int(row_1h["reg_state_lag1"])
                if pd.notna(row_1h["reg_state_lag1"])
                else None,
                "coastal_wind_ms": _clean(row_1h["coastal_wind_lag1"]),
                "inland_wind_ms": _clean(row_1h["inland_wind_lag1"]),
                "solar_irradiance_wm2": _clean(row_1h["solar_irr_lag1"]),
                "target_3h_solar_fcst_mw": _clean(row_3h["target_solar_fcst_mw"]),
                "target_3h_wind_fcst_mw": _clean(row_3h["target_wind_total_fcst_mw"]),
                "target_3h_fossil_gas_fcst_mw": _clean(row_3h["target_fossil_gas_fcst_mw"]),
                "target_3h_ren_share_pct": (
                    round(100.0 * float(row_3h["target_ren_share_fcst"]), 1)
                    if pd.notna(row_3h["target_ren_share_fcst"])
                    else None
                ),
            },
        }

    def predict_live(self, *, force_refresh: bool = False) -> dict[str, Any]:
        """Fetch live 8-day window from TenneT, NED.nl, and KNMI (cached for 15 minutes)."""
        now_mono = time.monotonic()
        if (
            not force_refresh
            and self._cache_payload is not None
            and now_mono < self._cache_expires_at
        ):
            return {**self._cache_payload, "cached": True}

        cfg = self._settings or Settings()
        now_utc = datetime.now(UTC)
        # 8-day lookback satisfies 7d lag while fitting inside 1 single TenneT API call (< 25d)
        start_utc = (now_utc - timedelta(days=8)).replace(minute=0, second=0, microsecond=0)
        end_tennet = now_utc + timedelta(hours=1)
        end_ned = now_utc + timedelta(hours=6)

        tennet_rows = TennetClient(cfg.tennet_api_key).fetch_settlement_prices(
            start_utc, end_tennet
        )
        ned_rows = NedClient(cfg.ned_api_key).fetch_utilizations(start_utc, end_ned)
        knmi_rows = KnmiClient(cfg.knmi_api_key).fetch_observations(start_utc, end_tennet)

        gold_df, latest_settled_utc = align_raw_to_gold_15m(
            tennet_rows, ned_rows, knmi_rows, future_hours=4
        )
        payload = self.predict_from_gold_frame(gold_df, latest_settled_utc, cached=False)
        self._cache_payload = payload
        self._cache_expires_at = now_mono + self.cache_ttl_seconds
        return payload

    def predict_manual(self, *, horizon: str, features: dict[str, float]) -> dict[str, Any]:
        """Score a manual feature dictionary (missing features default to NaN for XGBoost)."""
        if horizon == "1h":
            model, feat_names, tau, cal_key = (
                self.model_1h,
                self.features_1h,
                self.threshold_1h,
                "1h_xgb_expB",
            )
        elif horizon == "3h":
            model, feat_names, tau, cal_key = (
                self.model_3h,
                self.features_3h,
                self.threshold_3h,
                "3h_xgb_expC",
            )
        else:
            raise ValueError("horizon must be '1h' or '3h'.")

        row = {name: float(features[name]) if name in features else np.nan for name in feat_names}
        X = pd.DataFrame([row], columns=feat_names)
        raw_p = float(model.predict_proba(X)[0, 1])
        p = float(self.calibrators[cal_key].transform(np.array([raw_p]))[0])
        return {
            "horizon": horizon,
            "model": cal_key,
            "prob_neg_surplus": round(p, 4),
            "prob_pct": round(100.0 * p, 2),
            "bess_threshold": tau,
            "bess_action": "CHARGE" if p >= tau else "HOLD",
            "risk_level": _risk_band(p, tau),
            "provided_features": len([k for k in features if k in feat_names]),
            "total_model_features": len(feat_names),
        }
