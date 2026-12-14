# Dutch Electricity Imbalance & Negative-Price Forecasting (`nl_grid_weather_project`)

[![CI](https://github.com/FurkanOncu/nl_grid_weather_project/actions/workflows/ci.yml/badge.svg)](https://github.com/FurkanOncu/nl_grid_weather_project/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![DuckDB + dbt](https://img.shields.io/badge/Warehouse-DuckDB%20%2B%20dbt-FF694B)
![XGBoost + PyTorch TFT](https://img.shields.io/badge/ML%2FDL-XGBoost%20%2B%20PyTorch%20TFT-EE4C2C)
![FastAPI + Docker](https://img.shields.io/badge/Serving-FastAPI%20%2B%20Docker-009688?logo=fastapi&logoColor=white)

An end-to-end **Data Engineering, Analytics, and Machine Learning** project built on **2 full years (`2025-01-01` -> `2026-12-11`, `68,160` 15-minute intervals)** of live Dutch power grid and meteorological data.

The project integrates **TenneT** imbalance settlement prices, **NED.nl** renewable/fossil generation & forecasts, and **KNMI EDR** coastal/inland weather telemetry into a tested **Medallion Data Warehouse (DuckDB + dbt)**, powers a 3-page **Power BI** dashboard, and trains calibrated **Probabilistic ML & Deep Learning models (`Logistic Regression`, `XGBoost`, and a custom PyTorch `Temporal Fusion Transformer`)** to forecast **negative electricity surplus prices (`surplus_price_eur_mwh < 0`)** `1h` and `3h` ahead for **Grid Battery (BESS)** dispatch.

---

## Architecture

```mermaid
flowchart LR
    subgraph APIs["Live Dutch APIs"]
        T["TenneT API<br/>(15-min Imbalance Prices & Reg State)"]
        N["NED.nl API<br/>(10m Solar/Wind & 15m Gas)"]
        K["KNMI EDR API<br/>(10m Weather · 6 Coastal/Inland Stations)"]
    end

    subgraph Warehouse["Medallion Warehouse (DuckDB + dbt)"]
        B["Bronze (Append-Only)<br/>src/load_bronze.py"]
        S["Silver (dbt Views/Tables)<br/>DST-safe UTC · 10m→15m Energy Conservation<br/>≤30m Linear Weather Imputation"]
        G["Gold Star Schema (47/47 dbt PASS)<br/>fct_grid_imbalance_15m (68,160 ISPs)<br/>dim_calendar · dim_weather_station · dim_energy_type"]
    end

    subgraph Consumers["Analytics, ML & Serving"]
        BI["Power BI Dashboard<br/>(Gold Parquet + Custom Coupler Theme)"]
        ML["Leak-Free ML Pipeline (src/ml/)<br/>70/10/20 OOT + 48h Purge Gaps<br/>LogReg · XGBoost · PyTorch TFT"]
        API["Live FastAPI + Docker Service<br/>(src/api/ · Render Free Blueprint)<br/>15-min TTL Cache · BESS Signals"]
    end

    T & N & K --> B --> S --> G
    G --> BI
    G --> ML --> API
```

---

## Dataset & Strict Anti-Leakage Engineering

* **Time Spine:** `68,160` consecutive 15-minute **ISPs** *(Imbalance Settlement Periods)* from `2025-01-01` to `2026-12-11` (`0` timestamp gaps, `0` duplicates, `0` null target prices), covering two full annual seasonal cycles (`10,919` negative surplus intervals = **`16.02%`**, across `2,507` independent episodes).
* **10-min -> 15-min Conservation of Energy:** NED.nl 10-minute renewable volumes are aligned to TenneT's 15-minute grid via exact overlap-weighted splitting, verified daily by dbt test `assert_daily_energy_conservation` (`< 0.01%` relative error).
* **Publication Lag Audit (`src/ml/features.py`):**
  * **TenneT & KNMI:** Settled lags strictly `<= t - 1` (since delivery ISP `t` has not finished at forecast origin `start_utc[t]`).
  * **NED Actuals:** Audited median publication delay of **`+23.95h`** -> restricted strictly to `lag >= 24h` (`shift(96)`).
  * **NED Ex-Ante Forecasts:** Isolated via progressive **Feature Ablation** (`Exp A` Market+Calendar -> **`Exp B` 100% live-clean + KNMI + NED actuals >= 24h** -> **`Exp C` + NED forecasts**), with automated perturbation causality unit tests (`tests/test_ml_features_and_metrics.py`, `tests/test_ml_tft_and_calibration.py`) proving mathematically that `Exp B` has **zero future leakage**.
* **Chronological `70 / 10 / 20` OOT Split (+ `48h` Purge Gaps):**
  * **Train (`70%`):** `2025-01-01` -> `2026-05-12` (`47,712` ISPs, `17.38%` neg) — EDA & 5-fold Expanding-Window CV.
  * **Validation (`10%`):** `2026-05-14` -> `2026-07-22` (`6,623` ISPs, `19.04%` neg) — split chronologically into `Val-Cal` and `Val-Thresh` for calibration comparison and BESS threshold tuning.
  * **Locked Test (`20%`):** `2026-07-24` -> `2026-12-11` (`13,441` ISPs / `140` days, `9.74%` neg) — unlocked **once** for final evaluation.

---

## Final Locked Test Results (`Jul 25 – Dec 11, 2026` · `140` Days)

All calibrators and BESS decision thresholds ($\tau$) were frozen strictly on Validation before scoring Locked Test. Confidence intervals use **400-iteration Day-Block Bootstrapping** to respect intraday autocorrelation.

| Horizon | Model (`Exp B` = 100% live-clean · `Exp C` = +NED fcst) | Test `PR-AUC` *(95% CI)* | `Onset PR-AUC` *(0->1)* | `Brier Skill Score` | `Precision` @ $\tau$ | **1 MW BESS PnL (€0 fee)** | **BESS PnL (€20/MWh fee)** |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`1h`** | Persistence (`lag1`) | `0.4651` *(0.406–0.523)* | `0.0370` | `+0.2854` | `65.7%` | `-€572` | `-€7,117` |
| **`1h`** | Logistic Regression (`Exp B`) | `0.7305` *(0.662–0.791)* | `0.3437` | `+0.5225` | `80.9%` | `+€5,442` | `+€1,902` |
| **`1h`** | **XGBoost Tuned (`Exp B`, 100% live)** | **`0.7556`** *(0.687–0.825)* | **`0.4051`** *(11x Pers.)* | **`+0.5673`** | **`82.3%`** | **`+€5,812`** *(47.9% Oracle)* | **`+€2,262`** |
| **`1h`** | PyTorch TFT (`Exp C`) | `0.7538` *(0.675–0.824)* | `0.3822` | `+0.5502` | `86.8%` | `+€5,660` | `+€2,895` |
| **`1h`** | Logistic Regression (`Exp C`) | `0.7708` *(0.703–0.820)* | `0.3954` | `+0.5547` | `87.4%` | `+€6,028` | — |
| **`1h`** | XGBoost Tuned (`Exp C`) | `0.7546` *(0.681–0.816)* | `0.4078` | `+0.5531` | `85.1%` | `+€4,874` *(€53.7/MWh)* | **`+€3,059`** |
| **`3h`** | Persistence (`lag1`) | `0.2160` *(0.169–0.262)* | `0.0652` | `-0.2575` | `39.7%` | `-€21,909` | `-€28,454` |
| **`3h`** | **XGBoost Tuned (`Exp B`, 100% live)** | **`0.6167`** *(0.533–0.706)* | **`0.4895`** | **`+0.4448`** | `73.3%` | **`+€4,212`** *(€35.1/MWh)* | `+€1,812` |
| **`3h`** | **XGBoost Tuned (`Exp C`, +NED)** | **`0.6760`** *(0.586–0.754)* | **`0.5570`** | **`+0.4786`** | **`80.5%`** | **`+€4,623`** *(€54.7/MWh)* | **`+€2,933`** |
| **`3h`** | Logistic Regression (`Exp C`) | `0.6865` *(0.595–0.755)* | `0.5662` | `+0.4789` | `79.2%` | `+€4,735` | — |
| **`3h`** | PyTorch TFT (`Exp C`) | `0.5440` *(0.450–0.646)* | `0.4090` | `+0.3904` | `58.9%` | `+€1,372` | `-€2,048` |

---

## Key Scientific & Business Findings

1. **Zero Winter False-Alarm Collapse (Regime-Shift Generalization):** Even though Train (`17.4%`) and Validation (`19.0%`) sit in higher-prevalence windows, `XGBoost (1h Exp B)` tracks the seasonal decline cleanly on Locked Test—from `21.3%` predicted vs. `22.0%` actual in July down to `1.78%` vs. `0.97%` in November (`0.07%` FPR, only 2 false alarms) and `0.93%` vs. `0.00%` in December (**`0` false alarms, `€0` lost**).
2. **Proper Scoring Rules Beat `scale_pos_weight` & Post-Hoc Over-Calibration:** Applying `scale_pos_weight` (`~4.81`) yielded zero `PR-AUC` gain while slashing `Brier Skill Score` in half (`+0.494` -> `+0.243`). Training on the native distribution with `binary:logistic` / `BCEWithLogitsLoss` produced naturally well-calibrated probabilities that outperformed both Platt and Isotonic scaling out-of-sample across all 12 model configurations.
3. **Asymmetric BESS Economics Drive Thresholding:** On Train, true negative-price rewards averaged `+€53.55/MWh` while positive-price false alarms cost `-€100.23/MWh` (analytical break-even `~65.2%`). Independent profit optimization on Validation consistently converged to $\tau \in [0.58, 0.71]$, turning naive Persistence's `-€572` (`1h`) / `-€21,909` (`3h`) losses into **`+€5,812` (`1h Exp B`)** and **`+€4,623` (`3h Exp C`)** net profit.
4. **Feature Ablation Solves Deployment Strategy:** At **`1h`**, 100% live-clean `Exp B` (TenneT + KNMI + `>=24h` NED actuals) matches `Exp C` (`PR-AUC 0.7556` vs `0.7546`) with **zero Train-Serving Skew**. At **`3h`**, ex-ante NED forecasts (`Exp C`) unlock a large jump (`PR-AUC 0.6167` -> `0.6760`, `€54.71/MWh` avg margin) that remains resilient even under `8%` simulated live forecast noise.
5. **SHAP Confirms Physical Market Mechanics:** At `1h Exp B`, real-time KNMI solar ramps (`solar_irr_diff_1h`), wind speed (`national_wind_lag1`), and rolling minimum price (`surplus_roll_min_1h`) dominate; at `3h Exp C`, forecasted renewable share (`target_ren_share_fcst`) and thermal floor (`target_fossil_gas_fcst_mw`) dominate.

---

## Repository Structure

```text
nl_grid_weather_project/
├── src/
│   ├── clients/                   # Resilient httpx + tenacity clients (TenneT, NED.nl, KNMI EDR)
│   ├── load_bronze.py             # Append-only DuckDB Bronze ingestion CLI
│   ├── export_gold.py             # Exports Gold star schema tables to Parquet for Power BI
│   ├── run_daily.py               # Daily incremental runner (Bronze -> dbt build -> Parquet)
│   ├── seed_ci_duckdb.py          # Offline synthetic/sample DuckDB seeder for CI
│   ├── ml/
│   │   ├── splits.py              # Chronological 70/10/20 OOT split + 48h purge + Expanding CV
│   │   ├── features.py            # Leak-free Exp A / B / C feature builder (shared by training & live API)
│   │   ├── metrics.py             # PR-AUC, Onset PR-AUC, BSS, Day-Block Bootstrap & BESS backtest
│   │   ├── models_tabular.py      # Naive baselines, Logistic Regression & XGBoost pipelines
│   │   ├── models_tft.py          # Custom PyTorch Temporal Fusion Transformer (VSN + LSTM + Attn)
│   │   └── calibration.py         # Uncalibrated / Platt / Isotonic selection & BESS thresholding
│   └── api/
│       ├── live_inference.py      # In-memory 15-min alignment, 15-min TTL cache & XGBoost inference
│       ├── app.py                 # FastAPI service (/, /health, /predict/live, /predict/manual)
│       └── dashboard.html         # Live web UI displaying 1h/3h probabilities & BESS CHARGE/HOLD
├── dbt_nl_grid/                   # dbt Silver & Gold SQL models + 36 automated data tests
├── notebooks/
│   ├── 01_eda.ipynb               # Initial raw API exploration & price heavy-tail audit
│   ├── 02_cleaning_audit.ipynb    # DST alignment, KNMI imputation & 10m->15m energy conservation
│   ├── 03_ml_eda_and_split.ipynb  # Locked 70/10/20 OOT split & strictly Train-only EDA
│   ├── 04_baselines_and_xgboost.ipynb  # Baselines, Exp A/B/C ablations, CV tuning & imbalance tests
│   ├── 05_tft_and_calibration.ipynb    # GPU PyTorch TFT training, VSN weights, calibration & BESS tau
│   └── 06_test_shap_and_backtest.ipynb # Locked Test, Bootstrap CIs, winter audit, SHAP & BESS PnL
├── dashboards/                    # Power BI custom Coupler-style theme JSON & 1920x1080 canvas builder
├── models/                        # Frozen winning XGBoost artifacts + JSON evaluation summaries
├── Dockerfile                     # Lightweight CPU-only python:3.13-slim image for Render Free (512 MB)
├── render.yaml                    # Infrastructure-as-Code Render Blueprint (auto-deploy from GitHub)
└── tests/                         # 27 offline unit, client, pipeline, API & strict ML causality tests
```

---

## Quickstart

```bash
# 1. Install package + dev, ML & API dependencies
pip install -e ".[dev,ml,api]"

# 2. Configure API keys (copy .env.example -> .env; never committed)
cp .env.example .env

# 3. Run offline lint & unit tests (including strict anti-leakage causality & API tests)
ruff check src tests
pytest -v

# 4. Run incremental ingestion -> dbt Silver/Gold build -> Parquet export
python -m src.run_daily --lookback-days 5

# Or run a historical backfill for specific dates / sources:
python -m src.load_bronze --start-date 2025-01-01 --end-date 2026-06-01
dbt build --project-dir dbt_nl_grid --profiles-dir dbt_nl_grid
python -m src.export_gold
```

---

## Live Production API & Deployment (`FastAPI + Docker + Render`)

The winning production models (`models/xgb_1h_expB.joblib` and `models/xgb_3h_expC.joblib`) are packaged into a lightweight, CPU-only **FastAPI** web service designed to run comfortably inside **Render Free Tier (`512 MB RAM`)**. It shares the exact `src/ml/features.py` feature builder used in training (zero Train-Serving Skew) and enforces a **15-minute in-memory TTL cache** on `/predict/live` so repeated dashboard clicks respect TenneT's `25 calls/day` quota.

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Interactive live dashboard displaying 1h & 3h probabilities, BESS `CHARGE / HOLD` signals, and live Dutch grid telemetry |
| `/docs` | `GET` | Auto-generated OpenAPI / Swagger interactive API documentation |
| `/health` | `GET` | Health probe reporting loaded artifacts, feature counts, BESS thresholds, and cache TTL |
| `/predict/live` | `GET` | Fetches the live 8-day TenneT + NED.nl + KNMI window (1 TenneT call), aligns to 15-min Gold schema, and returns 1h & 3h forecasts |
| `/predict/manual` | `POST` | Offline what-if inference endpoint accepting custom feature values without calling external APIs |

```bash
# Run locally with Uvicorn (visit http://localhost:8000 and http://localhost:8000/docs)
uvicorn src.api.app:app --reload --port 8000

# Build & run via Docker
docker build -t nl-grid-forecaster .
docker run --rm -p 8000:8000 --env-file .env nl-grid-forecaster
```

**Cloud Deployment (Render):** Connect this GitHub repository in Render (`New -> Blueprint` using `render.yaml`, or `New -> Web Service` with Docker runtime), add `TENNET_API_KEY`, `NED_API_KEY`, and `KNMI_API_KEY` as environment variables, and deploy.

---

## Roadmap
- [x] **Steps 1–3:** Resilient TenneT, NED.nl & KNMI Bronze ingestion + dbt Silver/Gold warehouse (`47/47 PASS`) + Power BI dashboard
- [x] **Steps 4–6:** 2-year dataset backfill (`68,160` ISPs), strict OOT/CV ML pipeline (`LogReg`, `XGBoost`, `PyTorch TFT`), calibration, SHAP & BESS backtest
- [x] **Step 7:** Live production inference API (**FastAPI + Docker + Render Blueprint**) with interactive dashboard & 15-minute quota-safe caching
