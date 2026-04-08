#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Two-stage (no leakage):\n"
            "Stage A bridge: from cutoff=D-5 12:00 recursively predict up to D 23:00.\n"
            "Stage B forecast: using history<=cutoff + bridge preds as past, recursively predict D+1~D+4 (96h).\n"
            "Split by reference_date 6:2:2; evaluate full test."
        )
    )
    p.add_argument("--data", default="processed/price_data/price_cleaned.parquet")
    p.add_argument("--time_col", default="")
    p.add_argument("--target_col", default="")
    p.add_argument("--latency_days", type=float, default=5.0)
    p.add_argument("--cutoff_hour", type=int, default=12)
    p.add_argument("--reference_stride_days", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--out_dir", default="outputs/metrics/price")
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
    raise ValueError(f"找不到列：preferred={preferred} candidates={candidates} 实际列={list(df.columns)}")


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if y_true.size == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan")}
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = np.clip(np.abs(y_true), 1e-6, None)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def _ensure_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col]).dt.floor("H")
    out["year"] = out[time_col].dt.year
    out["month"] = out[time_col].dt.month
    out["day"] = out[time_col].dt.day
    out["weekday"] = out[time_col].dt.dayofweek
    out["hour"] = out[time_col].dt.hour
    out["day_of_year"] = out[time_col].dt.dayofyear
    out["week_of_year"] = out[time_col].dt.isocalendar().week.astype(int)
    out["season"] = out["month"] % 12 // 3 + 1

    import holidays

    years = range(int(out["year"].min()), int(out["year"].max()) + 2)
    china_holidays = holidays.China(years=years)
    out["is_holiday"] = out[time_col].dt.date.isin(china_holidays).astype(int)
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    out["is_workday"] = ((out["weekday"] < 5) & (out["is_holiday"] == 0)).astype(int)
    return out


def _train_xgb_one_step(df_feat: pd.DataFrame, feature_cols: List[str], seed: int, val_ratio: float):
    import xgboost as xgb

    d = df_feat.sort_values("datetime").copy()
    n = len(d)
    n_train = int(n * (1 - float(val_ratio)))
    tr = d.iloc[:n_train]
    va = d.iloc[n_train:]
    X_tr = tr[feature_cols].fillna(0)
    y_tr = tr["y"].values
    X_va = va[feature_cols].fillna(0)
    y_va = va["y"].values

    model = xgb.XGBRegressor(
        n_estimators=5000,
        learning_rate=0.03,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=int(seed),
        n_jobs=0,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


def _recursive_forecast_generic_fast(
    df_full: pd.DataFrame,
    model,
    feature_cols: List[str],
    cutoff: pd.Timestamp,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
) -> pd.DataFrame:
    """
    从给定 cutoff 的历史真实数据起，递归预测 start_time..end_time。
    - rolling 特征仅使用“上一小时结束”的窗口（历史真实 + 之前预测）
    - lag 直接从 y_all 索引取值
    """
    base_cols = [
        "year",
        "month",
        "day",
        "weekday",
        "hour",
        "day_of_year",
        "week_of_year",
        "season",
        "is_holiday",
        "is_weekend",
        "is_workday",
    ]

    # 需要至少 30 天用于 roll30d，且至少 28 天用于 lag28d；这里要求到 cutoff 连续
    start_need = cutoff - pd.Timedelta(hours=30 * 24)
    hist0 = df_full[(df_full["datetime"] >= start_need) & (df_full["datetime"] <= cutoff)][["datetime", "y"]].copy()
    hist0 = hist0.sort_values("datetime").drop_duplicates(subset=["datetime"])
    idx = pd.date_range(hist0["datetime"].min(), cutoff, freq="H")
    if len(hist0) != len(idx) or not hist0["datetime"].reset_index(drop=True).equals(pd.Series(idx)):
        return pd.DataFrame(columns=["datetime", "price_da_pred"])

    y_hist = hist0["y"].to_numpy(dtype=float)
    if not np.isfinite(y_hist).all():
        return pd.DataFrame(columns=["datetime", "price_da_pred"])

    # rolling windows
    win1 = 24
    win3 = 72
    win7 = 168
    win30 = 720
    dq1 = deque(y_hist[-win1:], maxlen=win1)
    dq3 = deque(y_hist[-win3:], maxlen=win3)
    dq7 = deque(y_hist[-win7:], maxlen=win7)
    dq30 = deque(y_hist[-win30:], maxlen=win30)

    def _sum(dq: deque) -> float:
        return float(np.sum(np.fromiter(dq, dtype=float))) if len(dq) else 0.0

    sum1 = _sum(dq1)
    sum3 = _sum(dq3)
    sum7 = _sum(dq7)
    sum30 = _sum(dq30)
    sumsq1 = float(np.sum(np.square(np.fromiter(dq1, dtype=float)))) if len(dq1) else 0.0
    sumsq7 = float(np.sum(np.square(np.fromiter(dq7, dtype=float)))) if len(dq7) else 0.0

    def _push(val: float):
        nonlocal sum1, sum3, sum7, sum30, sumsq1, sumsq7
        # 1d
        if len(dq1) == win1:
            old = dq1[0]
            sum1 -= float(old)
            sumsq1 -= float(old) * float(old)
        dq1.append(val)
        sum1 += float(val)
        sumsq1 += float(val) * float(val)
        # 3d
        if len(dq3) == win3:
            old = dq3[0]
            sum3 -= float(old)
        dq3.append(val)
        sum3 += float(val)
        # 7d
        if len(dq7) == win7:
            old = dq7[0]
            sum7 -= float(old)
            sumsq7 -= float(old) * float(old)
        dq7.append(val)
        sum7 += float(val)
        sumsq7 += float(val) * float(val)
        # 30d
        if len(dq30) == win30:
            old = dq30[0]
            sum30 -= float(old)
        dq30.append(val)
        sum30 += float(val)

    def _mean(sumv: float, n: int) -> float:
        return sumv / max(n, 1)

    def _std(sumv: float, sumsq: float, n: int) -> float:
        if n < 2:
            return 0.0
        mean = sumv / n
        var = max(sumsq / n - mean * mean, 0.0)
        return float(np.sqrt(var))

    # y_all aligned to t0
    y_all = list(y_hist)
    t0 = hist0["datetime"].min()

    fut_dt = pd.date_range(start_time, end_time, freq="H")
    out_dt = []
    out_pred = []
    for t in fut_dt:
        k = int((t - t0) / pd.Timedelta(hours=1))

        def _lag(hours: int) -> float:
            j = k - hours
            if j < 0 or j >= len(y_all):
                return 0.0
            return float(y_all[j])

        cal = _ensure_time_features(pd.DataFrame({"datetime": [t]}), "datetime").iloc[0]
        row = {c: float(cal[c]) for c in base_cols}
        row["lag_1d"] = _lag(24)
        row["lag_2d"] = _lag(48)
        row["lag_3d"] = _lag(72)
        row["lag_7d"] = _lag(168)
        row["lag_14d"] = _lag(336)
        row["lag_28d"] = _lag(672)
        row["roll_mean_1d"] = _mean(sum1, len(dq1))
        row["roll_std_1d"] = _std(sum1, sumsq1, len(dq1))
        row["roll_mean_3d"] = _mean(sum3, len(dq3))
        row["roll_mean_7d"] = _mean(sum7, len(dq7))
        row["roll_std_7d"] = _std(sum7, sumsq7, len(dq7))
        row["roll_mean_30d"] = _mean(sum30, len(dq30))

        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}]).apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = float(model.predict(X_row)[0])

        y_all.append(pred)
        _push(pred)
        out_dt.append(t)
        out_pred.append(pred)

    return pd.DataFrame({"datetime": pd.to_datetime(out_dt), "price_da_pred": np.array(out_pred, dtype=float)})


def main() -> None:
    args = _parse_args()
    np.random.seed(int(args.seed))

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    df0 = _read_table(data_path)
    time_col = _pick_col(df0, args.time_col, ["datetime", "时间", "date_time"])
    target_col = _pick_col(df0, args.target_col, ["日前电价", "��ǰ���", "day_ahead_price", "price_da_true"])

    df = df0[[time_col, target_col]].rename(columns={time_col: "datetime", target_col: "y"}).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.floor("H")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["datetime", "y"]).drop_duplicates(subset=["datetime"]).sort_values("datetime")

    # refs split 6:2:2
    dt_min = df["datetime"].min().normalize()
    dt_max = df["datetime"].max().normalize()
    refs = list(pd.date_range(dt_min, dt_max, freq=f"{max(int(args.reference_stride_days),1)}D"))
    valid = []
    for ref in refs:
        ref = pd.to_datetime(ref).normalize()
        cutoff = (ref - pd.Timedelta(days=float(args.latency_days))) + pd.Timedelta(hours=int(args.cutoff_hour))
        if cutoff - pd.Timedelta(days=30) < df["datetime"].min():
            continue
        if ref + pd.Timedelta(days=4, hours=23) > df["datetime"].max():
            continue
        valid.append(ref)
    if len(valid) < 50:
        raise RuntimeError(f"可用 reference_date 太少：{len(valid)}")

    n = len(valid)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    refs_train = valid[:n_train]
    refs_val = valid[n_train : n_train + n_val]
    refs_test = valid[n_train + n_val :]

    # train asof cutoff (last train ref)
    asof_ref = refs_train[-1]
    asof_cutoff = (asof_ref - pd.Timedelta(days=float(args.latency_days))) + pd.Timedelta(hours=int(args.cutoff_hour))
    df_avail = df[df["datetime"] <= asof_cutoff].copy()
    df_avail = _ensure_time_features(df_avail, "datetime")

    feature_cols = [
        "year",
        "month",
        "day",
        "weekday",
        "hour",
        "day_of_year",
        "week_of_year",
        "season",
        "is_holiday",
        "is_weekend",
        "is_workday",
        "lag_1d",
        "lag_2d",
        "lag_3d",
        "lag_7d",
        "lag_14d",
        "lag_28d",
        "roll_mean_1d",
        "roll_std_1d",
        "roll_mean_3d",
        "roll_mean_7d",
        "roll_std_7d",
        "roll_mean_30d",
    ]

    # build training features on available history (true y only)
    df_feat = df_avail.copy()
    df_feat = df_feat.sort_values("datetime").reset_index(drop=True)
    # lags/rolling computed on true y for training
    for d in [1, 2, 3, 7, 14, 28]:
        df_feat[f"lag_{d}d"] = df_feat["y"].shift(d * 24)
    df_feat["roll_mean_1d"] = df_feat["y"].rolling(window=24, min_periods=24).mean().shift(1)
    df_feat["roll_std_1d"] = df_feat["y"].rolling(window=24, min_periods=24).std().shift(1)
    df_feat["roll_mean_3d"] = df_feat["y"].rolling(window=72, min_periods=72).mean().shift(1)
    df_feat["roll_mean_7d"] = df_feat["y"].rolling(window=168, min_periods=168).mean().shift(1)
    df_feat["roll_std_7d"] = df_feat["y"].rolling(window=168, min_periods=168).std().shift(1)
    df_feat["roll_mean_30d"] = df_feat["y"].rolling(window=720, min_periods=720).mean().shift(1)
    # rename lag columns to match
    df_feat = df_feat.rename(
        columns={
            "lag_1d": "lag_1d",
            "lag_2d": "lag_2d",
            "lag_3d": "lag_3d",
            "lag_7d": "lag_7d",
            "lag_14d": "lag_14d",
            "lag_28d": "lag_28d",
        }
    )
    # after building lag_*d columns
    df_feat["lag_1d"] = df_feat["lag_1d"]
    df_feat["lag_2d"] = df_feat["lag_2d"]
    df_feat["lag_3d"] = df_feat["lag_3d"]
    df_feat["lag_7d"] = df_feat["lag_7d"]
    df_feat["lag_14d"] = df_feat["lag_14d"]
    df_feat["lag_28d"] = df_feat["lag_28d"]
    df_feat = df_feat.dropna(subset=["y"])
    # also drop where key features NaN
    df_feat = df_feat.dropna(subset=["lag_28d", "roll_mean_30d", "roll_mean_7d"])

    # train two models: bridge and forecast share same one-step formulation here
    bridge_model = _train_xgb_one_step(df_feat[["datetime", "y", *feature_cols]], feature_cols, int(args.seed) + 1, float(args.val_ratio))
    forecast_model = _train_xgb_one_step(df_feat[["datetime", "y", *feature_cols]], feature_cols, int(args.seed) + 2, float(args.val_ratio))

    from src.utils.data_latency import compute_d_minus_cutoff

    rows = []
    for ref in refs_test:
        ref = pd.to_datetime(ref).normalize()
        cutoff = compute_d_minus_cutoff(ref, float(args.latency_days), int(args.cutoff_hour), tz=None)

        # Stage A: bridge to D 23:00
        bridge_end = ref + pd.Timedelta(hours=23)
        bridge_pred = _recursive_forecast_generic_fast(
            df_full=df,
            model=bridge_model,
            feature_cols=feature_cols,
            cutoff=cutoff,
            start_time=cutoff + pd.Timedelta(hours=1),
            end_time=bridge_end,
        )
        if bridge_pred.empty:
            continue

        # Build augmented df for Stage B: true<=cutoff plus bridge preds up to D 23
        hist_true = df[df["datetime"] <= cutoff][["datetime", "y"]].copy()
        hist_true = hist_true.sort_values("datetime").drop_duplicates(subset=["datetime"])
        bridge_as_y = bridge_pred.rename(columns={"price_da_pred": "y"})
        aug = pd.concat([hist_true, bridge_as_y], ignore_index=True).sort_values("datetime").drop_duplicates(subset=["datetime"], keep="last")

        # Stage B: forecast D+1..D+4 23:00
        hs = ref + pd.Timedelta(days=1)
        he = ref + pd.Timedelta(days=4, hours=23)
        pred96 = _recursive_forecast_generic_fast(
            df_full=aug,
            model=forecast_model,
            feature_cols=feature_cols,
            cutoff=bridge_end,  # now "known" up to D 23 by bridge preds
            start_time=hs,
            end_time=he,
        )
        if pred96.empty or len(pred96) != 96:
            continue

        true96 = df[(df["datetime"] >= hs) & (df["datetime"] <= he)][["datetime", "y"]].rename(columns={"y": "y_true"})
        merged = pred96.merge(true96, on="datetime", how="left")

        m_all = _reg_metrics(merged["y_true"].values, merged["price_da_pred"].values)
        rows.append({"ref": ref.strftime("%Y-%m-%d"), "scope": "overall_96h", **m_all})
        m12 = merged[(merged["datetime"] >= hs) & (merged["datetime"] < hs + pd.Timedelta(hours=13))]
        rows.append({"ref": ref.strftime("%Y-%m-%d"), "scope": "D+1_00to12", **_reg_metrics(m12["y_true"].values, m12["price_da_pred"].values)})
        for d in [1, 2, 3, 4]:
            ds = ref + pd.Timedelta(days=d)
            de = ds + pd.Timedelta(days=1)
            md = merged[(merged["datetime"] >= ds) & (merged["datetime"] < de)]
            rows.append({"ref": ref.strftime("%Y-%m-%d"), "scope": f"D+{d}", **_reg_metrics(md["y_true"].values, md["price_da_pred"].values)})

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    per_ref_path = out_dir / f"two_stage_bridge_eval_per_ref_{stamp}.csv"
    pd.DataFrame(rows).to_csv(per_ref_path, index=False, encoding="utf-8-sig")

    dfm = pd.DataFrame(rows)
    summary = dfm.groupby("scope")[["MAE", "RMSE", "MAPE"]].mean().reset_index()
    summary_path = out_dir / f"two_stage_bridge_eval_summary_{stamp}.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    meta = {
        "asof_ref": asof_ref.strftime("%Y-%m-%d"),
        "refs_total": len(valid),
        "refs_train": len(refs_train),
        "refs_val": len(refs_val),
        "refs_test": len(refs_test),
        "refs_eval": int(dfm["ref"].nunique()) if not dfm.empty else 0,
        "cutoff_rule": f"D-{args.latency_days:g} {args.cutoff_hour:02d}:00",
        "feature_cols": feature_cols,
        "note": "two-stage: bridge to D 23 then forecast D+1~D+4; both stages recursive, but stage B recursion starts from D not cutoff.",
    }
    (out_dir / f"two_stage_bridge_eval_meta_{stamp}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(str(summary_path))
    print(str(per_ref_path))


if __name__ == "__main__":
    main()

