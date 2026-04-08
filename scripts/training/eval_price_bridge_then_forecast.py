#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Bridge-then-forecast (no leakage): from cutoff=D-5 12:00, recursively predict up to D+4 23:00.\n"
            "Reports full 96h metrics (D+1~D+4) and D+1 morning (00~12) metrics as a 'bridge_to_D12' proxy."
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
    p.add_argument("--max_test_refs", type=int, default=50, help="评估的 test reference_date 数量上限（完整 test 很慢）")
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


def _add_lag_rolling_features(df: pd.DataFrame, time_col: str, target_col: str) -> pd.DataFrame:
    out = df.sort_values(time_col).copy()
    out["lag_7d"] = out[target_col].shift(7 * 24)
    out["lag_14d"] = out[target_col].shift(14 * 24)
    out["lag_28d"] = out[target_col].shift(28 * 24)
    out["roll_mean_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).mean().shift(1)
    out["roll_mean_30d"] = out[target_col].rolling(window=30 * 24, min_periods=7 * 24).mean().shift(1)
    out["roll_std_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).std().shift(1)
    return out


def _train_recursive_model(df_hist: pd.DataFrame, feature_cols: List[str], seed: int, val_ratio: float):
    import xgboost as xgb

    d = df_hist.sort_values("datetime").copy()
    n = len(d)
    n_train = int(n * (1 - float(val_ratio)))
    tr = d.iloc[:n_train]
    va = d.iloc[n_train:]
    X_tr = tr[feature_cols].fillna(0)
    y_tr = tr["y"].values
    X_va = va[feature_cols].fillna(0)
    y_va = va["y"].values

    model = xgb.XGBRegressor(
        n_estimators=4000,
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


def _recursive_forecast_from_cutoff(
    df_full: pd.DataFrame,
    model,
    feature_cols: List[str],
    cutoff: pd.Timestamp,
    end_time: pd.Timestamp,
) -> pd.DataFrame:
    """
    从 cutoff 开始（<=cutoff 的 y 为真实），递归逐小时预测 (cutoff+1h .. end_time)。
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
    hist0 = df_full[df_full["datetime"] <= cutoff][["datetime", "y"]].copy()
    hist0 = hist0.sort_values("datetime").drop_duplicates(subset=["datetime"])
    hist = _ensure_time_features(hist0, "datetime")

    fut_dt = pd.date_range(cutoff + pd.Timedelta(hours=1), end_time, freq="H")
    fut = pd.DataFrame({"datetime": fut_dt})
    fut = _ensure_time_features(fut, "datetime")
    fut["y"] = np.nan

    full = pd.concat([hist.assign(_is_future=0), fut.assign(_is_future=1)], ignore_index=True).sort_values("datetime").reset_index(drop=True)

    idx_future = full.index[full["_is_future"] == 1].to_numpy()
    for i in idx_future:
        window = full.loc[:i, ["datetime", "y", *base_cols]].copy()
        window = _add_lag_rolling_features(window, "datetime", "y")
        row = window.iloc[-1]
        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}]).apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = float(model.predict(X_row)[0])
        full.at[i, "y"] = pred

    out = full[full["_is_future"] == 1][["datetime", "y"]].rename(columns={"y": "price_da_pred"}).copy()
    return out


def _recursive_forecast_fast(
    df_full: pd.DataFrame,
    model,
    feature_cols: List[str],
    cutoff: pd.Timestamp,
    end_time: pd.Timestamp,
) -> pd.DataFrame:
    """
    性能优化版递归：避免每一步重复 rolling。
    - rolling 都在“上一小时结束”窗口上计算（只用已知 y：历史真实 + 之前预测）
    - lag_7d/14d/28d 用固定索引取值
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

    hist0 = df_full[df_full["datetime"] <= cutoff][["datetime", "y"]].copy()
    hist0 = hist0.sort_values("datetime").drop_duplicates(subset=["datetime"])
    if hist0.empty:
        return pd.DataFrame(columns=["datetime", "price_da_pred"])

    # 需要至少 28 天历史才能计算 lag_28d；并要求小时连续（否则跳过该 ref）
    start_need = cutoff - pd.Timedelta(hours=28 * 24)
    hist0 = hist0[hist0["datetime"] >= start_need].copy()
    idx = pd.date_range(hist0["datetime"].min(), cutoff, freq="H")
    if len(hist0) != len(idx) or not hist0["datetime"].reset_index(drop=True).equals(pd.Series(idx)):
        return pd.DataFrame(columns=["datetime", "price_da_pred"])

    y_hist = hist0["y"].to_numpy(dtype=float)
    if not np.isfinite(y_hist).all():
        return pd.DataFrame(columns=["datetime", "price_da_pred"])

    from collections import deque

    win7 = 7 * 24
    win30 = 30 * 24
    dq7 = deque(y_hist[-win7:], maxlen=win7)
    dq30 = deque(y_hist[-win30:], maxlen=win30)
    sum7 = float(np.sum(dq7))
    sumsq7 = float(np.sum(np.square(dq7)))
    sum30 = float(np.sum(dq30))

    def _push(val: float):
        nonlocal sum7, sumsq7, sum30
        if len(dq7) == win7:
            old = dq7[0]
            sum7 -= float(old)
            sumsq7 -= float(old) * float(old)
        dq7.append(val)
        sum7 += float(val)
        sumsq7 += float(val) * float(val)

        if len(dq30) == win30:
            old30 = dq30[0]
            sum30 -= float(old30)
        dq30.append(val)
        sum30 += float(val)

    def _mean7() -> float:
        return sum7 / max(len(dq7), 1)

    def _std7() -> float:
        n = len(dq7)
        if n < 2:
            return 0.0
        mean = sum7 / n
        var = max(sumsq7 / n - mean * mean, 0.0)
        return float(np.sqrt(var))

    def _mean30() -> float:
        return sum30 / max(len(dq30), 1)

    fut_dt = pd.date_range(cutoff + pd.Timedelta(hours=1), end_time, freq="H")
    if len(fut_dt) == 0:
        return pd.DataFrame(columns=["datetime", "price_da_pred"])

    y_all = list(y_hist)
    t0 = hist0["datetime"].min()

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
        row["lag_7d"] = _lag(7 * 24)
        row["lag_14d"] = _lag(14 * 24)
        row["lag_28d"] = _lag(28 * 24)
        row["roll_mean_7d"] = _mean7()
        row["roll_mean_30d"] = _mean30()
        row["roll_std_7d"] = _std7()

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

    # reference_date split 6:2:2 (time order)
    dt_min = df["datetime"].min().normalize()
    dt_max = df["datetime"].max().normalize()
    refs = list(pd.date_range(dt_min, dt_max, freq=f"{max(int(args.reference_stride_days),1)}D"))
    # valid refs: need y up to D+4 23 and cutoff history for lag/rolling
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

    # train recursive model on history available as of last train ref cutoff
    asof_ref = refs_train[-1]
    asof_cutoff = (asof_ref - pd.Timedelta(days=float(args.latency_days))) + pd.Timedelta(hours=int(args.cutoff_hour))
    df_avail = df[df["datetime"] <= asof_cutoff].copy()
    df_avail = _ensure_time_features(df_avail, "datetime")
    df_avail = _add_lag_rolling_features(df_avail, "datetime", "y")
    df_avail = df_avail.sort_values("datetime").iloc[28 * 24 :].copy()
    df_avail = df_avail.dropna(subset=["y"])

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
        "lag_7d",
        "lag_14d",
        "lag_28d",
        "roll_mean_7d",
        "roll_mean_30d",
        "roll_std_7d",
    ]

    model = _train_recursive_model(df_avail, feature_cols, int(args.seed), float(args.val_ratio))

    # eval on subset of test refs
    if int(args.max_test_refs) > 0:
        refs_eval = refs_test[: int(args.max_test_refs)]
    else:
        refs_eval = refs_test

    from src.utils.data_latency import compute_d_minus_cutoff

    all_rows = []
    for ref in refs_eval:
        ref = pd.to_datetime(ref).normalize()
        cutoff = compute_d_minus_cutoff(ref, float(args.latency_days), int(args.cutoff_hour), tz=None)
        end_time = ref + pd.Timedelta(days=4, hours=23)
        pred_all = _recursive_forecast_fast(df, model, feature_cols, cutoff=cutoff, end_time=end_time)

        # extract D+1~D+4
        hs = ref + pd.Timedelta(days=1)
        he = hs + pd.Timedelta(hours=96)
        pred96 = pred_all[(pred_all["datetime"] >= hs) & (pred_all["datetime"] < he)].copy()
        true96 = df[(df["datetime"] >= hs) & (df["datetime"] < he)][["datetime", "y"]].rename(columns={"y": "y_true"})
        merged = pred96.merge(true96, on="datetime", how="left")

        # overall
        m_all = _reg_metrics(merged["y_true"].values, merged["price_da_pred"].values)
        all_rows.append({"ref": ref.strftime("%Y-%m-%d"), "scope": "overall_96h", **m_all})
        # D+1 morning 00-12 (13h) as proxy for bridge_to_D12 usefulness
        m12 = merged[(merged["datetime"] >= hs) & (merged["datetime"] < hs + pd.Timedelta(hours=13))]
        m_morn = _reg_metrics(m12["y_true"].values, m12["price_da_pred"].values)
        all_rows.append({"ref": ref.strftime("%Y-%m-%d"), "scope": "D+1_00to12", **m_morn})
        for d in [1, 2, 3, 4]:
            ds = ref + pd.Timedelta(days=d)
            de = ds + pd.Timedelta(days=1)
            md = merged[(merged["datetime"] >= ds) & (merged["datetime"] < de)]
            mm = _reg_metrics(md["y_true"].values, md["price_da_pred"].values)
            all_rows.append({"ref": ref.strftime("%Y-%m-%d"), "scope": f"D+{d}", **mm})

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    per_ref_path = out_dir / f"bridge_recursive_eval_per_ref_{stamp}.csv"
    pd.DataFrame(all_rows).to_csv(per_ref_path, index=False, encoding="utf-8-sig")

    dfm = pd.DataFrame(all_rows)
    summary = dfm.groupby("scope")[["MAE", "RMSE", "MAPE"]].mean().reset_index()
    summary_path = out_dir / f"bridge_recursive_eval_summary_{stamp}.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    meta = {
        "asof_ref": asof_ref.strftime("%Y-%m-%d"),
        "refs_total": len(valid),
        "refs_train": len(refs_train),
        "refs_val": len(refs_val),
        "refs_test": len(refs_test),
        "refs_eval": len(refs_eval),
        "cutoff_rule": f"D-{args.latency_days:g} {args.cutoff_hour:02d}:00",
        "feature_cols": feature_cols,
    }
    (out_dir / f"bridge_recursive_eval_meta_{stamp}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(str(summary_path))
    print(str(per_ref_path))


if __name__ == "__main__":
    main()

