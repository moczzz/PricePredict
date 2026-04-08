#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成 Web 仪表盘用的「2025 全年」对比数据（预测 vs 真实）。
不依赖用户临时预测结果，统一写入 outputs/dashboard_2025/。

输出：
- longcycle_2025_hourly.csv      datetime, price_da_pred, price_da_true
- shortterm_2025_hourly.csv     datetime, price_da_pred, price_da_true, reference_date, horizon_h
- direction_2025_daily.csv      target_day, horizon, feature_date, prob_lgb, prob_xgb, true_label
- dashboard_summary_2025.csv    task, metric, value
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _ensure_out_dir() -> Path:
    out = PROJECT_ROOT / "outputs" / "dashboard_2025"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _load_market_prices() -> pd.DataFrame:
    from src.utils.config import load_config
    from src.data.price_data_loader import PriceDataLoader

    cfg = load_config(PROJECT_ROOT / "configs" / "data" / "price_data_config.yaml")
    loader = PriceDataLoader(cfg.get("loader", {}))
    df = loader.load_market_price_data(PROJECT_ROOT / "data" / "2023-2025全市场电价数据.xlsx")
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


def _truth_2025_hourly(market: pd.DataFrame) -> pd.DataFrame:
    d = market.copy()
    d = d[(d["datetime"] >= "2025-01-01") & (d["datetime"] < "2026-01-01")].copy()
    d = d[["datetime", "日前电价", "实时电价"]].rename(columns={"日前电价": "price_da_true", "实时电价": "price_rt_true"})
    return d


def build_longcycle_2025(market: pd.DataFrame, out_dir: Path) -> Path:
    """
    调用交付包 longcycle predict-only 一次，预测 2025 全年小时。
    """
    out_path = out_dir / "longcycle_2025_hourly.csv"
    if out_path.exists():
        return out_path

    hist = market[["datetime", "日前电价"]].rename(columns={"日前电价": "price_da_true"}).copy()
    tmp_hist = out_dir / "_tmp_history_da.csv"
    hist.to_csv(tmp_hist, index=False, encoding="utf-8-sig")

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "price_longcycle_hourly_bundle" / "predict_only_longcycle_hourly.py"),
        "--history",
        str(tmp_hist),
        "--start",
        "2025-01-01",
        "--horizon_months",
        "12",
        "--models_dir",
        str(PROJECT_ROOT / "price_longcycle_hourly_bundle" / "models" / "current"),
        "--out",
        str(out_path),
    ]
    logger.info("运行 longcycle 2025 预测（一次性）…")
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "").strip())
    if not out_path.exists():
        raise RuntimeError(f"未生成输出: {out_path}")
    return out_path


def build_shortterm_2025(market: pd.DataFrame, out_dir: Path) -> Path:
    """
    复用短周期交付包的同款逻辑，但在本脚本内循环 reference_date 生成全年覆盖。
    """
    out_path = out_dir / "shortterm_2025_hourly.csv"
    if out_path.exists():
        return out_path

    from src.utils.data_latency import compute_d_minus_cutoff
    import xgboost as xgb
    import joblib

    model_dir = PROJECT_ROOT / "price_shortterm_cutoff_relative_bundle" / "models" / "current"
    meta = pd.read_json(model_dir / "meta.json", typ="series").to_dict()
    base_feature_cols = list(meta["base_feature_cols"])

    stage1 = xgb.XGBRegressor()
    stage1.load_model(str(model_dir / "stage1_model.json"))
    ridge = joblib.load(model_dir / "stage2_ridge.joblib")
    bias_table = pd.read_csv(model_dir / "bias_table_dplus1_dplus2.csv")
    bias_keys = tuple(meta.get("selected_bias_keys") or ["horizon_hour", "weekday", "is_holiday"])

    # history series (day-ahead price)
    df = market[["datetime", "日前电价"]].rename(columns={"日前电价": "y"}).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.floor("H")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["datetime", "y"]).drop_duplicates(subset=["datetime"]).sort_values("datetime")
    y_series = df.set_index("datetime")["y"].sort_index()

    # import helper functions from bundle script
    from price_shortterm_cutoff_relative_bundle.predict_only_shortterm_cutoff_relative import (
        _calendar_features,
        _sin_cos,
        _safe_expm1,
        _stage2_features_from_stage1_pred,
    )

    refs = pd.date_range("2024-12-31", "2025-12-30", freq="D")
    rows = []
    logger.info(f"短周期 2025：循环 reference_date 共 {len(refs)} 次…")

    for ref in refs:
        ref = pd.to_datetime(ref).normalize()
        cutoff = compute_d_minus_cutoff(ref, latency_days=float(meta["latency_days"]), cutoff_hour=int(meta["cutoff_hour"]), tz=None)
        cutoff = pd.to_datetime(cutoff)
        if cutoff not in y_series.index:
            continue

        r24 = y_series.rolling(window=24, min_periods=24)
        r72 = y_series.rolling(window=72, min_periods=72)
        r168 = y_series.rolling(window=168, min_periods=168)
        r720 = y_series.rolling(window=720, min_periods=720)

        lag_hours = [0, 24, 48, 72, 168, 336, 672]
        lag_vals = {}
        ok = True
        for h in lag_hours:
            ts = cutoff - pd.Timedelta(hours=int(h))
            if ts not in y_series.index:
                ok = False
                break
            lag_vals[f"lag_from_cutoff_{h}h"] = float(y_series.loc[ts])
        if not ok:
            continue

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
            continue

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

        s1_pred = _safe_expm1(stage1.predict(X[base_feature_cols].fillna(0)))
        s2_extra = _stage2_features_from_stage1_pred(X, s1_pred)
        X_s2 = pd.concat([X[base_feature_cols].reset_index(drop=True), s2_extra.reset_index(drop=True)], axis=1).fillna(0)
        resid = ridge.predict(X_s2)
        y_pred = s1_pred.copy()
        mask34 = X["horizon_day"].to_numpy() >= 3
        y_pred[mask34] = s1_pred[mask34] + resid[mask34]

        tmp = X[list(bias_keys) + ["horizon_day"]].copy()
        tmp["_idx"] = np.arange(len(tmp), dtype=int)
        tmp = tmp.merge(bias_table, on=list(bias_keys), how="left")
        bias = tmp["bias"].fillna(0.0).to_numpy(dtype=float)
        mask12 = X["horizon_day"].to_numpy() <= 2
        y_pred[mask12] = y_pred[mask12] + bias[mask12]

        out = pd.DataFrame({"datetime": pd.to_datetime(fut_dt), "price_da_pred": y_pred})
        out["reference_date"] = ref.strftime("%Y-%m-%d")
        out["horizon_h"] = np.arange(1, 97, dtype=int)

        # merge true for the 96h window
        true_win = df[(df["datetime"] >= horizon_start) & (df["datetime"] < horizon_start + pd.Timedelta(hours=96))][["datetime", "y"]].copy()
        true_win = true_win.rename(columns={"y": "price_da_true"})
        out = out.merge(true_win, on="datetime", how="left")

        # only keep hours in 2025
        out = out[(out["datetime"] >= "2025-01-01") & (out["datetime"] < "2026-01-01")].copy()
        if not out.empty:
            rows.append(out)

    if not rows:
        raise RuntimeError("未生成任何短周期 2025 预测结果（可能历史缺小时或模型文件缺失）。")

    full = pd.concat(rows, ignore_index=True)
    full["datetime"] = pd.to_datetime(full["datetime"])
    # 多个 reference_date 可能覆盖同一小时：保留 horizon_h 最小的那条（更接近真实使用）
    full = full.sort_values(["datetime", "horizon_h"]).drop_duplicates(subset=["datetime"], keep="first")
    full = full.sort_values("datetime").reset_index(drop=True)
    full.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def build_direction_2025(market: pd.DataFrame, out_dir: Path) -> Path:
    out_path = out_dir / "direction_2025_daily.csv"
    if out_path.exists():
        return out_path

    import lightgbm as lgb
    import xgboost as xgb
    from src.utils.config import load_config
    from src.da_vs_rt_price_only import build_features_table_price_only

    feat_cfg = load_config(PROJECT_ROOT / "configs" / "features" / "price_features_config.yaml")
    data_cfg = load_config(PROJECT_ROOT / "configs" / "data" / "price_data_config.yaml")
    proc_cfg = data_cfg.get("processor", {})

    # features by date
    feats = build_features_table_price_only(market, feat_cfg, proc_cfg)
    feats = feats.sort_values("date").reset_index(drop=True)
    feats["date"] = pd.to_datetime(feats["date"]).dt.normalize()
    feats = feats.set_index("date")

    # true label by target day: daily mean da vs rt
    m = market.copy()
    m["date"] = pd.to_datetime(m["datetime"]).dt.normalize()
    daily = m.groupby("date")[["日前电价", "实时电价"]].mean().reset_index()
    daily["true_label"] = (daily["日前电价"] > daily["实时电价"]).astype(int)
    daily = daily.set_index("date")

    latency = int(feat_cfg.get("engineer", {}).get("data_latency_days", 5))
    horizons = [1, 2, 3, 4]

    model_dir = PROJECT_ROOT / "price_da_vs_rt_bundle" / "models" / "current"
    booster_map = {f"D+{h}": lgb.Booster(model_file=str(model_dir / f"price_da_vs_rt_D+{h}_lgb.txt")) for h in horizons}
    xgb_map = {}
    for h in horizons:
        clf = xgb.XGBClassifier()
        clf.load_model(str(model_dir / f"price_da_vs_rt_D+{h}_xgb.json"))
        xgb_map[f"D+{h}"] = clf

    # feature cols from meta
    meta = pd.read_json(model_dir / "meta.json", typ="series").to_dict()
    feature_cols = list(meta.get("feature_cols") or [])
    if not feature_cols:
        feature_cols = [c for c in feats.columns if pd.api.types.is_numeric_dtype(feats[c]) and not str(c).startswith("y_")]

    rows = []
    target_days = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    for td in target_days:
        td = pd.to_datetime(td).normalize()
        if td not in daily.index:
            continue
        true = int(daily.loc[td, "true_label"])
        for h in horizons:
            horizon = f"D+{h}"
            fd = td - pd.Timedelta(days=latency + h)
            if fd not in feats.index:
                continue
            X = feats.loc[[fd], feature_cols].fillna(0.0)
            prob_lgb = float(booster_map[horizon].predict(X)[0])
            prob_xgb = float(xgb_map[horizon].predict_proba(X)[0, 1])
            rows.append(
                {
                    "target_day": td.strftime("%Y-%m-%d"),
                    "horizon": horizon,
                    "feature_date": fd.strftime("%Y-%m-%d"),
                    "prob_lgb": prob_lgb,
                    "prob_xgb": prob_xgb,
                    "true_label": true,
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def main() -> None:
    out_dir = _ensure_out_dir()
    market = _load_market_prices()
    truth2025 = _truth_2025_hourly(market)

    # longcycle
    p_long = build_longcycle_2025(market, out_dir)
    df_long = pd.read_csv(p_long)
    df_long["datetime"] = pd.to_datetime(df_long["datetime"])
    df_long = df_long[(df_long["datetime"] >= "2025-01-01") & (df_long["datetime"] < "2026-01-01")].copy()
    df_long = df_long.merge(truth2025[["datetime", "price_da_true"]], on="datetime", how="left", suffixes=("", "_t"))
    if "price_da_true_t" in df_long.columns and df_long["price_da_true"].isna().any():
        df_long["price_da_true"] = df_long["price_da_true"].fillna(df_long["price_da_true_t"])
    df_long = df_long[["datetime", "price_da_pred", "price_da_true"]].copy()
    df_long.to_csv(out_dir / "longcycle_2025_hourly.csv", index=False, encoding="utf-8-sig")

    # shortterm
    p_short = build_shortterm_2025(market, out_dir)
    df_short = pd.read_csv(p_short)
    df_short["datetime"] = pd.to_datetime(df_short["datetime"])
    df_short = df_short[(df_short["datetime"] >= "2025-01-01") & (df_short["datetime"] < "2026-01-01")].copy()
    df_short.to_csv(out_dir / "shortterm_2025_hourly.csv", index=False, encoding="utf-8-sig")

    # direction
    p_dir = build_direction_2025(market, out_dir)

    # summary
    def mape(a, b, *, min_denom: float = 1.0) -> float:
        a = pd.to_numeric(a, errors="coerce")
        b = pd.to_numeric(b, errors="coerce")
        m = ~(a.isna() | b.isna()) & (a.abs() >= float(min_denom))
        a, b = a[m], b[m]
        if len(a) == 0:
            return float("nan")
        denom = a.abs()
        return float(((a.sub(b).abs() / denom).mean()) * 100.0)

    srows = []
    srows.append({"task": "longcycle", "metric": "MAPE_2025", "value": mape(df_long["price_da_true"], df_long["price_da_pred"])})
    srows.append({"task": "shortterm", "metric": "MAPE_2025", "value": mape(df_short["price_da_true"], df_short["price_da_pred"])})

    try:
        dfd = pd.read_csv(p_dir)
        # 以 xgb prob>=0.5 作为分类
        pred = (pd.to_numeric(dfd["prob_xgb"], errors="coerce") >= 0.5).astype(int)
        true = pd.to_numeric(dfd["true_label"], errors="coerce").astype(int)
        acc = float((pred == true).mean()) if len(true) else float("nan")
        srows.append({"task": "direction", "metric": "ACC_2025_xgb", "value": acc})
    except Exception:
        pass

    pd.DataFrame(srows).to_csv(out_dir / "dashboard_summary_2025.csv", index=False, encoding="utf-8-sig")
    logger.info(f"已生成仪表盘数据: {out_dir}")
    print(str(out_dir))


if __name__ == "__main__":
    main()

