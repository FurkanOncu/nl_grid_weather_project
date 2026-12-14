"""Custom PyTorch Temporal Fusion Transformer (TFT) for binary imbalance-risk classification.

Implements the canonical TFT building blocks (Lim et al., 2021):
  * Gated Linear Units (GLU) & Gated Residual Networks (GRN)
  * Past & Future Variable Selection Networks (VSN) yielding interpretable variable weights
  * Sequence-to-Sequence LSTM encoder-decoder separating past-observed from future-known covariates
  * Causal Multi-Head Self-Attention + Gated Add & Norm + binary classification head
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.ml.features import ISPS_PER_DAY
from src.ml.splits import SplitConfig, make_oot_split

TFTExperiment = Literal["B", "C"]

PAST_CHANNEL_NAMES: list[str] = [
    "surplus_price_eur_mwh",
    "shortage_price_eur_mwh",
    "imbalance_spread_eur_mwh",
    "regulation_state",
    "y_neg_surplus",
    "coastal_wind_speed_ms",
    "inland_wind_speed_ms",
    "wind_grad_coastal_inland",
    "delta_coastal_wind_ms",
    "national_solar_irradiance_wm2",
    "national_air_temp_c",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "solar_actual_mw_lag24h",
    "wind_total_actual_mw_lag24h",
]

FUTURE_CALENDAR_NAMES: list[str] = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_dst",
]

FUTURE_NED_FCST_NAMES: list[str] = [
    "solar_forecast_mw",
    "wind_onshore_forecast_mw",
    "wind_offshore_forecast_mw",
    "fossil_gas_forecast_mw",
    "total_ren_forecast_mw",
]


class GatedLinearUnit(nn.Module):
    """GLU(x) = Linear_a(x) * sigmoid(Linear_b(x))."""

    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.proj(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GatedResidualNetwork(nn.Module):
    """GRN: ELU -> Linear -> Dropout -> GLU -> Residual + LayerNorm."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.drop = nn.Dropout(dropout)
        self.glu = GatedLinearUnit(d_hidden, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = self.elu(self.fc1(x))
        h = self.drop(self.fc2(h))
        return self.norm(residual + self.glu(h))


class VariableSelectionNetwork(nn.Module):
    """Per-timestep Variable Selection Network returning fused representation & feature weights."""

    def __init__(self, n_vars: int, d_model: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        # Per-variable linear embedding + shared GRN transform
        self.var_embeds = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_vars)])
        self.var_grns = nn.ModuleList(
            [
                GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
                for _ in range(n_vars)
            ]
        )
        self.weight_grn = GatedResidualNetwork(
            n_vars * d_model, d_model, n_vars, dropout=dropout
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, V)
        embedded = []
        transformed = []
        for i in range(self.n_vars):
            e = self.var_embeds[i](x[..., i : i + 1])  # (B, T, D)
            embedded.append(e)
            transformed.append(self.var_grns[i](e))

        flat = torch.cat(embedded, dim=-1)  # (B, T, V * D)
        weights = torch.softmax(self.weight_grn(flat), dim=-1)  # (B, T, V)

        stacked = torch.stack(transformed, dim=-2)  # (B, T, V, D)
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=-2)  # (B, T, D)
        return fused, weights


class TemporalFusionClassifier(nn.Module):
    """Compact PyTorch Temporal Fusion Transformer for binary event probability forecasting."""

    def __init__(
        self,
        *,
        n_past_vars: int,
        n_future_vars: int,
        d_model: int = 48,
        n_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.n_past_vars = n_past_vars
        self.n_future_vars = n_future_vars
        self.d_model = d_model

        self.past_vsn = VariableSelectionNetwork(n_past_vars, d_model, dropout=dropout)
        self.future_vsn = VariableSelectionNetwork(n_future_vars, d_model, dropout=dropout)

        self.encoder_lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.decoder_lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)

        self.lstm_gate = GatedLinearUnit(d_model, d_model)
        self.lstm_norm = nn.LayerNorm(d_model)
        self.enrichment_grn = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.attn_gate = GatedLinearUnit(d_model, d_model)
        self.attn_norm = nn.LayerNorm(d_model)

        self.ff_grn = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(
        self, x_past: torch.Tensor, x_future: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_past: (B, L, V_p), x_future: (B, H, V_f)
        past_emb, past_w = self.past_vsn(x_past)
        fut_emb, fut_w = self.future_vsn(x_future)

        enc_out, (h_n, c_n) = self.encoder_lstm(past_emb)
        dec_out, _ = self.decoder_lstm(fut_emb, (h_n, c_n))

        lstm_seq = torch.cat([enc_out, dec_out], dim=1)  # (B, L + H, D)
        vsn_seq = torch.cat([past_emb, fut_emb], dim=1)
        temporal = self.lstm_norm(vsn_seq + self.lstm_gate(lstm_seq))

        enriched = self.enrichment_grn(temporal)
        seq_len = enriched.size(1)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=enriched.device, dtype=torch.bool), diagonal=1
        )
        attn_out, _ = self.attn(enriched, enriched, enriched, attn_mask=causal_mask)
        attn_fused = self.attn_norm(enriched + self.attn_gate(attn_out))

        # Final target delivery step `t + h` sits at position -1
        target_repr = self.final_norm(temporal[:, -1, :] + self.ff_grn(attn_fused[:, -1, :]))
        logit = self.head(target_repr).squeeze(-1)
        return logit, past_w, fut_w


@dataclass
class TFTFeatureScaler:
    """Standardizer + median imputer fitted strictly on Train rows with outlier clipping."""

    medians: np.ndarray
    means: np.ndarray
    stds: np.ndarray
    clip_val: float = 8.0

    @classmethod
    def fit(cls, arr: np.ndarray, clip_val: float = 8.0) -> TFTFeatureScaler:
        medians = np.nanmedian(arr, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        filled = np.where(np.isfinite(arr), arr, medians)
        means = filled.mean(axis=0)
        stds = filled.std(axis=0)
        stds = np.where(stds < 1e-6, 1.0, stds)
        return cls(
            medians=medians.astype(np.float32),
            means=means.astype(np.float32),
            stds=stds.astype(np.float32),
            clip_val=clip_val,
        )

    def transform(self, arr: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(arr), arr, self.medians)
        scaled = (filled - self.means) / self.stds
        return np.clip(scaled, -self.clip_val, self.clip_val).astype(np.float32)

    def to_dict(self) -> dict[str, list[float] | float]:
        return {
            "medians": self.medians.tolist(),
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
            "clip_val": self.clip_val,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TFTFeatureScaler:
        return cls(
            medians=np.asarray(d["medians"], dtype=np.float32),
            means=np.asarray(d["means"], dtype=np.float32),
            stds=np.asarray(d["stds"], dtype=np.float32),
            clip_val=float(d["clip_val"]),
        )


def build_tft_channel_frames(
    df: pd.DataFrame, *, experiment: TFTExperiment
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-row past-observed and future-known channel DataFrames (strictly causal)."""
    ordered = df.sort_values("start_utc").reset_index(drop=True)
    local_ts = ordered["start_utc"].dt.tz_convert("Europe/Amsterdam")
    hour_frac = local_ts.dt.hour + local_ts.dt.minute / 60.0
    dow = local_ts.dt.dayofweek
    doy = local_ts.dt.dayofyear

    hour_sin = np.sin(2.0 * np.pi * hour_frac / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour_frac / 24.0)
    dow_sin = np.sin(2.0 * np.pi * dow / 7.0)
    dow_cos = np.cos(2.0 * np.pi * dow / 7.0)
    doy_sin = np.sin(2.0 * np.pi * doy / 365.25)
    doy_cos = np.cos(2.0 * np.pi * doy / 365.25)
    is_wknd = (dow >= 5).astype(np.float32)

    past_df = pd.DataFrame(
        {
            "surplus_price_eur_mwh": ordered["surplus_price_eur_mwh"].astype(np.float32),
            "shortage_price_eur_mwh": ordered["shortage_price_eur_mwh"].astype(np.float32),
            "imbalance_spread_eur_mwh": ordered["imbalance_spread_eur_mwh"].astype(np.float32),
            "regulation_state": ordered["regulation_state"].astype(np.float32),
            "y_neg_surplus": ordered["y_neg_surplus"].astype(np.float32),
            "coastal_wind_speed_ms": ordered["coastal_wind_speed_ms"].astype(np.float32),
            "inland_wind_speed_ms": ordered["inland_wind_speed_ms"].astype(np.float32),
            "wind_grad_coastal_inland": (
                ordered["coastal_wind_speed_ms"] - ordered["inland_wind_speed_ms"]
            ).astype(np.float32),
            "delta_coastal_wind_ms": ordered["delta_coastal_wind_ms"].astype(np.float32),
            "national_solar_irradiance_wm2": ordered["national_solar_irradiance_wm2"].astype(
                np.float32
            ),
            "national_air_temp_c": ordered["national_air_temp_c"].astype(np.float32),
            "hour_sin": hour_sin.astype(np.float32),
            "hour_cos": hour_cos.astype(np.float32),
            "doy_sin": doy_sin.astype(np.float32),
            "doy_cos": doy_cos.astype(np.float32),
            "is_weekend": is_wknd,
            # Shifted >= 24h at each encoder step k so NED actual pub lag is strictly respected
            "solar_actual_mw_lag24h": ordered["solar_actual_mw"]
            .shift(ISPS_PER_DAY)
            .astype(np.float32),
            "wind_total_actual_mw_lag24h": ordered["wind_total_actual_mw"]
            .shift(ISPS_PER_DAY)
            .astype(np.float32),
        }
    )

    fut_cols: dict[str, pd.Series] = {
        "hour_sin": hour_sin.astype(np.float32),
        "hour_cos": hour_cos.astype(np.float32),
        "dow_sin": dow_sin.astype(np.float32),
        "dow_cos": dow_cos.astype(np.float32),
        "doy_sin": doy_sin.astype(np.float32),
        "doy_cos": doy_cos.astype(np.float32),
        "is_weekend": is_wknd,
        "is_dst": ordered["is_dst"].astype(np.float32),
    }
    if experiment == "C":
        sol_f = ordered["solar_forecast_mw"].astype(np.float32)
        won_f = ordered["wind_onshore_forecast_mw"].astype(np.float32)
        woff_f = ordered["wind_offshore_forecast_mw"].astype(np.float32)
        gas_f = ordered["fossil_gas_forecast_mw"].astype(np.float32)
        fut_cols.update(
            {
                "solar_forecast_mw": sol_f,
                "wind_onshore_forecast_mw": won_f,
                "wind_offshore_forecast_mw": woff_f,
                "fossil_gas_forecast_mw": gas_f,
                "total_ren_forecast_mw": sol_f + won_f + woff_f,
            }
        )

    fut_df = pd.DataFrame(fut_cols)
    return past_df, fut_df


class TFTWindowDataset(Dataset):
    """Memory-efficient sliding-window PyTorch Dataset aligned to exact origin row indices."""

    def __init__(
        self,
        past_arr: np.ndarray,
        fut_arr: np.ndarray,
        y_arr: np.ndarray,
        origin_indices: np.ndarray,
        *,
        encoder_len: int = 48,
        horizon_steps: int = 4,
    ) -> None:
        self.past_arr = past_arr
        self.fut_arr = fut_arr
        self.y_arr = y_arr
        self.origin_indices = origin_indices.astype(np.int64)
        self.encoder_len = encoder_len
        self.horizon_steps = horizon_steps

    def __len__(self) -> int:
        return len(self.origin_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = int(self.origin_indices[idx])
        # Past window ends strictly at t - 1 (last settled ISP before origin `t`)
        x_past = self.past_arr[t - self.encoder_len : t]
        # Future known decoder covers delivery slots [t + 1 .. t + h]
        x_fut = self.fut_arr[t + 1 : t + self.horizon_steps + 1]
        y = self.y_arr[t + self.horizon_steps]
        return (
            torch.from_numpy(x_past),
            torch.from_numpy(x_fut),
            torch.tensor(y, dtype=torch.float32),
        )


@dataclass
class PreparedTFTData:
    """Scaled TFT channel matrices and split-aligned origin indices matching tabular models."""

    past_scaled: np.ndarray
    fut_scaled: np.ndarray
    y_all: np.ndarray
    past_scaler: TFTFeatureScaler
    fut_scaler: TFTFeatureScaler
    past_names: list[str]
    fut_names: list[str]
    fit_idx: np.ndarray
    es_val_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    val_meta: pd.DataFrame
    test_meta: pd.DataFrame
    encoder_len: int
    horizon_steps: int


def prepare_tft_data(
    df_all: pd.DataFrame,
    *,
    horizon_steps: int,
    experiment: TFTExperiment = "C",
    encoder_len: int = 48,
    split_config: SplitConfig | None = None,
    early_stop_frac: float = 0.15,
) -> PreparedTFTData:
    """Prepare scaled TFT sequence arrays aligned identically with tabular OOT splits.

    Carves `early_stop_frac` (with a 48h purge gap) out of the tail of Train strictly for
    PyTorch early stopping so the official Validation set stays 100% untouched.
    """
    ordered = df_all.sort_values("start_utc").reset_index(drop=True)
    oot = make_oot_split(ordered, split_config)
    cfg = oot.config

    past_df, fut_df = build_tft_channel_frames(ordered, experiment=experiment)
    past_raw = past_df.to_numpy(dtype=np.float32)
    fut_raw = fut_df.to_numpy(dtype=np.float32)
    y_all = ordered["y_neg_surplus"].to_numpy(dtype=np.float32)

    t_start, t_end = oot.train["start_utc"].min(), oot.train["start_utc"].max()
    v_start, v_end = oot.val["start_utc"].min(), oot.val["start_utc"].max()
    te_start, te_end = oot.test["start_utc"].min(), oot.test["start_utc"].max()

    # Fit scalers STRICTLY on Train rows
    train_row_mask = (ordered["start_utc"] >= t_start) & (ordered["start_utc"] <= t_end)
    past_scaler = TFTFeatureScaler.fit(past_raw[train_row_mask])
    fut_scaler = TFTFeatureScaler.fit(fut_raw[train_row_mask])

    past_scaled = past_scaler.transform(past_raw)
    fut_scaled = fut_scaler.transform(fut_raw)

    # Match exact tabular origin alignment: start after 7-day warm-up (672 - h)
    warmup = max(7 * ISPS_PER_DAY - horizon_steps, encoder_len + ISPS_PER_DAY)
    origin_ts = ordered["start_utc"]
    target_ts = ordered["start_utc"].shift(-horizon_steps)
    valid_global = (
        (pd.Series(np.arange(len(ordered))) >= warmup)
        & target_ts.notna()
    )

    def _indices_in(s: pd.Timestamp, e: pd.Timestamp) -> np.ndarray:
        m = valid_global & (origin_ts >= s) & (target_ts <= e)
        return np.flatnonzero(m.to_numpy())

    all_train_idx = _indices_in(t_start, t_end)
    val_idx = _indices_in(v_start, v_end)
    test_idx = _indices_in(te_start, te_end)

    # Internal early-stopping split strictly inside Train with purge gap
    n_es = int(len(all_train_idx) * early_stop_frac)
    gap = cfg.purge_steps
    fit_idx = all_train_idx[: -(n_es + gap)]
    es_val_idx = all_train_idx[-n_es:]

    def _meta_for(idxs: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "origin_start_utc": ordered["start_utc"].iloc[idxs].to_numpy(),
                "target_start_utc": ordered["start_utc"].iloc[idxs + horizon_steps].to_numpy(),
                "target_local_date": ordered["local_date"].iloc[idxs + horizon_steps].to_numpy(),
                "target_surplus_price_eur_mwh": ordered["surplus_price_eur_mwh"]
                .iloc[idxs + horizon_steps]
                .to_numpy(),
                "is_onset_eligible": (ordered["y_neg_surplus"].iloc[idxs - 1].to_numpy() == 0),
                "y_true": ordered["y_neg_surplus"]
                .iloc[idxs + horizon_steps]
                .to_numpy(dtype=np.int8),
            }
        )

    return PreparedTFTData(
        past_scaled=past_scaled,
        fut_scaled=fut_scaled,
        y_all=y_all,
        past_scaler=past_scaler,
        fut_scaler=fut_scaler,
        past_names=list(past_df.columns),
        fut_names=list(fut_df.columns),
        fit_idx=fit_idx,
        es_val_idx=es_val_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        val_meta=_meta_for(val_idx),
        test_meta=_meta_for(test_idx),
        encoder_len=encoder_len,
        horizon_steps=horizon_steps,
    )


def train_tft_classifier(
    data: PreparedTFTData,
    *,
    d_model: int = 48,
    n_heads: int = 4,
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    max_epochs: int = 25,
    patience: int = 5,
    seed: int = 42,
    device: str | None = None,
) -> tuple[TemporalFusionClassifier, list[dict[str, float]]]:
    """Train TemporalFusionClassifier with cosine LR decay and early stopping inside Train."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    train_ds = TFTWindowDataset(
        data.past_scaled,
        data.fut_scaled,
        data.y_all,
        data.fit_idx,
        encoder_len=data.encoder_len,
        horizon_steps=data.horizon_steps,
    )
    es_ds = TFTWindowDataset(
        data.past_scaled,
        data.fut_scaled,
        data.y_all,
        data.es_val_idx,
        encoder_len=data.encoder_len,
        horizon_steps=data.horizon_steps,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    es_loader = DataLoader(es_ds, batch_size=512, shuffle=False)

    model = TemporalFusionClassifier(
        n_past_vars=len(data.past_names),
        n_future_vars=len(data.fut_names),
        d_model=d_model,
        n_heads=n_heads,
        dropout=dropout,
    ).to(dev)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for xp, xf, yb in train_loader:
            xp, xf, yb = xp.to(dev), xf.to(dev), yb.to(dev)
            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(xp, xf)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            tr_n += len(yb)
        scheduler.step()

        model.eval()
        es_loss_sum, es_n = 0.0, 0
        with torch.no_grad():
            for xp, xf, yb in es_loader:
                xp, xf, yb = xp.to(dev), xf.to(dev), yb.to(dev)
                logits, _, _ = model(xp, xf)
                loss = criterion(logits, yb)
                es_loss_sum += float(loss.item()) * len(yb)
                es_n += len(yb)

        tr_loss = tr_loss_sum / max(tr_n, 1)
        es_loss = es_loss_sum / max(es_n, 1)
        history.append(
            {"epoch": epoch, "train_bce": round(tr_loss, 5), "es_val_bce": round(es_loss, 5)}
        )

        if es_loss < best_loss - 1e-4:
            best_loss = es_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict_tft(
    model: TemporalFusionClassifier,
    data: PreparedTFTData,
    indices: np.ndarray,
    *,
    batch_size: int = 512,
    device: str | None = None,
) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """Predict calibrated probabilities + mean Past/Future VSN variable importance weights."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)
    model.eval()

    ds = TFTWindowDataset(
        data.past_scaled,
        data.fut_scaled,
        data.y_all,
        indices,
        encoder_len=data.encoder_len,
        horizon_steps=data.horizon_steps,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    probs_list: list[np.ndarray] = []
    past_w_sum = np.zeros(len(data.past_names), dtype=np.float64)
    fut_w_sum = np.zeros(len(data.fut_names), dtype=np.float64)
    total_n = 0

    for xp, xf, _ in loader:
        xp, xf = xp.to(dev), xf.to(dev)
        logits, pw, fw = model(xp, xf)
        probs = torch.sigmoid(logits).cpu().numpy()
        probs_list.append(probs)
        # Average VSN weights over timesteps, then accumulate over batch
        past_w_sum += pw.mean(dim=1).sum(dim=0).cpu().numpy()
        fut_w_sum += fw.mean(dim=1).sum(dim=0).cpu().numpy()
        total_n += len(probs)

    all_probs = np.concatenate(probs_list).astype(np.float64)
    past_imp = {
        name: round(float(val / max(total_n, 1)), 4)
        for name, val in zip(data.past_names, past_w_sum, strict=True)
    }
    fut_imp = {
        name: round(float(val / max(total_n, 1)), 4)
        for name, val in zip(data.fut_names, fut_w_sum, strict=True)
    }
    return all_probs, past_imp, fut_imp
