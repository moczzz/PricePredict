#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict D+1~D+4 hourly (96h) using cutoff-relative combined model (stage1 log-xgb + ridge correct34 + bias12).")
    p.add_argument("--history", default="processed/price_data/price_cleaned.parquet", help="历史小时数据（CSV/Parquet）")
    p.add_argument("--reference_date", required=True, help="预测参考日 D（YYYY-MM-DD）")
    p.add_argument("--time_col", default="", help="时间列名（为空则尝试 datetime）")
    p.add_argument("--target_col", default="", help="目标列名（为空则按候选匹配）")
    p.add_argument("--model_dir", default="models/price_models/xgb_shortterm_hourly_cutoff_relative_stacked/current", help="模型目录（stage1_model.json, stage2_ridge.joblib, bias_table）")
    p.add_argument("--out", default="", help="输出CSV路径（为空则写到 outputs/predictions/price/）")
    return p.parse_args()


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _pick_col(df: pd.DataFrame, preferred: str, candidates: List[str]) -> str:
    if preferred and preferred in df.columns:
        return preferred
    for c in candidates:
        if c in df.columns:
            return c
    if len(df.columns) >= 2:
        return df.columns[1]
    raise ValueError(f"找不到列：preferred={preferred} candidates={candidates} 实际列={list(df.columns)[:50]}")


def _sin_cos(x: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    ang = 2.0 * np.pi * (x.astype(float) / float(period))
    return np.sin(ang), np.cos(ang)


def _calendar_features(dt: pd.DatetimeIndex) -> pd.DataFrame:
    import holidays

    df = pd.DataFrame({"datetime": pd.to_datetime(dt)})
    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["day"] = df["datetime"].dt.day
    df["weekday"] = df["datetime"].dt.dayofweek
    df["hour"] = df["datetime"].dt.hour
    df["day_of_year"] = df["datetime"].dt.dayofyear
    df["week_of_year"] = df["datetime"].dt.isocalendar().week.astype(int)
    df["season"] = df["month"] % 12 // 3 + 1

    years = range(int(df["year"].min()), int(df["year"].max()) + 2)
    china_holidays = holidays.China(years=years)
    df["is_holiday"] = df["datetime"].dt.date.isin(china_holidays).astype(int)
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["is_workday"] = ((df["weekday"] < 5) & (df["is_holiday"] == 0)).astype(int)
    return df


def _safe_expm1(y_log: np.ndarray) -> np.ndarray:
    return np.expm1(np.asarray(y_log, dtype=float))


def _stage2_features_from_stage1_pred(df_X: pd.DataFrame, stage1_pred: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame(index=df_X.index)
    out["stage1_pred"] = stage1_pred.astype(float)

    tmp = df_X[["horizon_h"]].copy()
    tmp["stage1_pred"] = out["stage1_pred"].values
    tmp = tmp.sort_values(["horizon_h"]).reset_index(drop=False).rename(columns={"index": "_idx"})
    tmp["stage1_pred_lag1"] = tmp["stage1_pred"].shift(1)
    tmp["stage1_pred_lag24"] = tmp["stage1_pred"].shift(24)
    tmp["_s1_shift1"] = tmp["stage1_pred"].shift(1)
    tmp["stage1_pred_rollmean24"] = tmp["_s1_shift1"].rolling(window=24, min_periods=1).mean()
    tmp["stage1_pred_rollstd24"] = tmp["_s1_shift1"].rolling(window=24, min_periods=2).std()
    tmp = tmp.set_index("_idx")

    out["stage1_pred_lag1"] = tmp["stage1_pred_lag1"]
    out["stage1_pred_lag24"] = tmp["stage1_pred_lag24"]
    out["stage1_pred_rollmean24"] = tmp["stage1_pred_rollmean24"]
    out["stage1_pred_rollstd24"] = tmp["stage1_pred_rollstd24"]
    return out.fillna(0.0)


def main() -> None:
    args = _parse_args()
    ref = pd.to_datetime(args.reference_date).normalize()

    hist_path = Path(args.history)
    if not hist_path.is_absolute():
        hist_path = project_root / hist_path
    df0 = _read_table(hist_path)
    time_col = _pick_col(df0, args.time_col, ["datetime", "时间", "date_time"])
    target_col = _pick_col(df0, args.target_col, ["日前电价", "��ǰ���", "day_ahead_price", "price_da_true"])

    df = df0[[time_col, target_col]].rename(columns={time_col: "datetime", target_col: "y"}).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.floor("H")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["datetime", "y"]).drop_duplicates(subset=["datetime"]).sort_values("datetime")

    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = project_root / model_dir
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))

    from src.utils.data_latency import compute_d_minus_cutoff

    cutoff = compute_d_minus_cutoff(ref, latency_days=float(meta["latency_days"]), cutoff_hour=int(meta["cutoff_hour"]), tz=None)
    cutoff = pd.to_datetime(cutoff)

    y_series = df.set_index("datetime")["y"].sort_index()
    if cutoff not in y_series.index:
        raise RuntimeError(f"cutoff={cutoff} 不在历史数据索引中（可能缺小时）")

    # build cutoff-relative stats
    r24 = y_series.rolling(window=24, min_periods=24)
    r72 = y_series.rolling(window=72, min_periods=72)
    r168 = y_series.rolling(window=168, min_periods=168)
    r720 = y_series.rolling(window=720, min_periods=720)

    lag_hours = [0, 24, 48, 72, 168, 336, 672]
    lag_vals = {}
    for h in lag_hours:
        ts = cutoff - pd.Timedelta(hours=int(h))
        if ts not in y_series.index:
            raise RuntimeError(f"缺少 lag_from_cutoff_{h}h 所需历史：{ts}")
        lag_vals[f"lag_from_cutoff_{h}h"] = float(y_series.loc[ts])

    roll_vals = {
        "roll_mean_1d_to_cutoff": float(r24.mean().loc[cutoff]),
        "roll_std_1d_to_cutoff": float(r24.std().loc[cutoff]),
        "roll_mean_3d_to_cutoff": float(r72.mean().loc[cutoff]),
        "roll_mean_7d_to_cutoff": float(r168.mean().loc[cutoff]),
        "roll_std_7d_to_cutoff": float(r168.std().loc[cutoff]),
        "roll_mean_30d_to_cutoff": float(r720.mean().loc[cutoff]),
        "p10_24h_to_cutoff": float(r24.quantile(0.10).loc[cutoff]),
        "p50_24h_to_cutoff": float(r24.quantile(0.50).loc[cutoff]),
        "p90_24h_to_cutoff": float(r24.quantile(0.90).loc[cutoff]),
        "amp_24h_to_cutoff": float(r24.max().loc[cutoff] - r24.min().loc[cutoff]),
        "p10_72h_to_cutoff": float(r72.quantile(0.10).loc[cutoff]),
        "p50_72h_to_cutoff": float(r72.quantile(0.50).loc[cutoff]),
        "p90_72h_to_cutoff": float(r72.quantile(0.90).loc[cutoff]),
        "amp_72h_to_cutoff": float(r72.max().loc[cutoff] - r72.min().loc[cutoff]),
        "p10_168h_to_cutoff": float(r168.quantile(0.10).loc[cutoff]),
        "p50_168h_to_cutoff": float(r168.quantile(0.50).loc[cutoff]),
        "p90_168h_to_cutoff": float(r168.quantile(0.90).loc[cutoff]),
        "amp_168h_to_cutoff": float(r168.max().loc[cutoff] - r168.min().loc[cutoff]),
    }
    roll_vals["delta_24h_at_cutoff"] = lag_vals["lag_from_cutoff_0h"] - lag_vals["lag_from_cutoff_24h"]
    roll_vals["delta_48h_at_cutoff"] = lag_vals["lag_from_cutoff_0h"] - lag_vals["lag_from_cutoff_48h"]
    roll_vals["delta_168h_at_cutoff"] = lag_vals["lag_from_cutoff_0h"] - lag_vals["lag_from_cutoff_168h"]

    if not np.isfinite(list(roll_vals.values())).all():
        raise RuntimeError("cutoff rolling/quantile 特征存在 NaN/inf：请检查历史是否不足 30 天或缺失")

    # future 96 hours
    horizon_start = ref + pd.Timedelta(days=1)
    fut_dt = pd.date_range(horizon_start, horizon_start + pd.Timedelta(hours=95), freq="H")
    X = _calendar_features(pd.DatetimeIndex(fut_dt))
    X["reference_date"] = ref
    X["cutoff"] = cutoff
    X["horizon_h"] = np.arange(1, 97, dtype=int)
    X["horizon_day"] = ((X["horizon_h"] - 1) // 24 + 1).astype(int)
    X["horizon_hour"] = ((X["horizon_h"] - 1) % 24).astype(int)
    hh_sin, hh_cos = _sin_cos(X["horizon_hour"].to_numpy(), 24.0)
    X["horizon_hour_sin"] = hh_sin
    X["horizon_hour_cos"] = hh_cos
    hd_sin, hd_cos = _sin_cos(X["horizon_day"].to_numpy(), 4.0)
    X["horizon_day_sin"] = hd_sin
    X["horizon_day_cos"] = hd_cos

    for k, v in {**lag_vals, **roll_vals}.items():
        X[k] = v

    base_feature_cols = list(meta["base_feature_cols"])

    # Stage-1 (log-target XGB)
    import xgboost as xgb

    stage1 = xgb.XGBRegressor()
    stage1.load_model(str(model_dir / "stage1_model.json"))
    s1_pred = _safe_expm1(stage1.predict(X[base_feature_cols].fillna(0)))

    # Stage-2 ridge corrector for D+3/D+4 only
    import joblib

    ridge = joblib.load(model_dir / "stage2_ridge.joblib")
    s2_extra = _stage2_features_from_stage1_pred(X, s1_pred)
    X_s2 = pd.concat([X[base_feature_cols].reset_index(drop=True), s2_extra.reset_index(drop=True)], axis=1).fillna(0)
    resid = ridge.predict(X_s2)
    y_pred = s1_pred.copy()
    mask34 = (X["horizon_day"].to_numpy() >= 3)
    y_pred[mask34] = s1_pred[mask34] + resid[mask34]

    # Bias table for D+1/D+2
    bias_table = pd.read_csv(model_dir / "bias_table_dplus1_dplus2.csv")
    bias_keys = tuple(meta.get("selected_bias_keys") or ["horizon_hour", "weekday", "is_holiday"])
    tmp = X[list(bias_keys) + ["horizon_day"]].copy()
    tmp["_idx"] = np.arange(len(tmp), dtype=int)
    tmp = tmp.merge(bias_table, on=list(bias_keys), how="left")
    bias = tmp["bias"].fillna(0.0).to_numpy(dtype=float)
    mask12 = (X["horizon_day"].to_numpy() <= 2)
    y_pred[mask12] = y_pred[mask12] + bias[mask12]

    out = pd.DataFrame({"datetime": pd.to_datetime(fut_dt), "price_da_pred": y_pred})
    out["reference_date"] = ref.strftime("%Y-%m-%d")
    out["cutoff"] = cutoff

    # attach true if present
    true_win = df[(df["datetime"] >= horizon_start) & (df["datetime"] < horizon_start + pd.Timedelta(hours=96))][["datetime", "y"]].copy()
    true_win = true_win.rename(columns={"y": "price_da_true"})
    out = out.merge(true_win, on="datetime", how="left")

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = project_root / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = project_root / "outputs" / "predictions" / "price"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"price_xgb_combined_pred_{ref.strftime('%Y%m%d')}_{stamp}.csv"

    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(str(out_path))


if __name__ == "__main__":
    main()

