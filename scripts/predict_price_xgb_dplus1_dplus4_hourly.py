#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))


DAYTYPE_WORKDAY = "workday"
DAYTYPE_SAT = "saturday"
DAYTYPE_SUN = "sunday"
DAYTYPE_HOLIDAY = "holiday"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict hourly D+1~D+4 (96h) day-ahead price using XGB models, cutoff at D-5 12:00")
    p.add_argument("--history", default="processed/price_data/price_cleaned.parquet", help="历史小时数据（CSV/Parquet）")
    p.add_argument("--reference_date", required=True, help="预测参考日 D（YYYY-MM-DD）")
    p.add_argument("--time_col", default="", help="时间列名（为空则尝试 datetime）")
    p.add_argument(
        "--target_col",
        default="",
        help="目标列名（为空则按候选自动匹配：日前电价/��ǰ���/day_ahead_price/price_da_true）",
    )
    p.add_argument("--model_dir", default="models/price_models/xgb_dplus1_dplus4_hourly/current", help="模型目录（含 meta.json 与4个模型json）")
    p.add_argument("--out", default="", help="输出CSV路径（为空则写到 outputs/predictions/price/）")
    p.add_argument("--calc_metrics", action="store_true", help="对 D+1~D+4 分别计算 MAE/RMSE/MAPE（需要历史真值）")
    return p.parse_args()


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in [".parquet"]:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _pick_col(df: pd.DataFrame, preferred: str, candidates: List[str]) -> str:
    if preferred and preferred in df.columns:
        return preferred
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"找不到列：preferred={preferred} candidates={candidates} 实际列={list(df.columns)[:50]}")


def _ensure_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col])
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


def _day_type_row(df: pd.DataFrame) -> pd.Series:
    dt = pd.Series(np.full(len(df), DAYTYPE_WORKDAY, dtype=object), index=df.index)
    dt[df["weekday"] == 5] = DAYTYPE_SAT
    dt[df["weekday"] == 6] = DAYTYPE_SUN
    dt[df["is_holiday"] == 1] = DAYTYPE_HOLIDAY
    return dt


def _add_lag_rolling_features(df: pd.DataFrame, time_col: str, target_col: str) -> pd.DataFrame:
    out = df.sort_values(time_col).copy()
    out["lag_1d"] = out[target_col].shift(1 * 24)
    out["lag_2d"] = out[target_col].shift(2 * 24)
    out["lag_3d"] = out[target_col].shift(3 * 24)
    out["lag_7d"] = out[target_col].shift(7 * 24)
    out["lag_14d"] = out[target_col].shift(14 * 24)
    out["lag_28d"] = out[target_col].shift(28 * 24)
    out["roll_mean_1d"] = out[target_col].rolling(window=1 * 24, min_periods=12).mean().shift(1)
    out["roll_std_1d"] = out[target_col].rolling(window=1 * 24, min_periods=12).std().shift(1)
    out["roll_mean_3d"] = out[target_col].rolling(window=3 * 24, min_periods=24).mean().shift(1)
    out["roll_mean_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).mean().shift(1)
    out["roll_mean_30d"] = out[target_col].rolling(window=30 * 24, min_periods=7 * 24).mean().shift(1)
    out["roll_std_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).std().shift(1)
    return out


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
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


def _load_models(model_dir: Path) -> tuple[dict, Dict[str, object]]:
    import xgboost as xgb

    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    model_files = meta["model_files"]
    models: Dict[str, object] = {}
    for dt, fname in model_files.items():
        p = model_dir / fname
        if not p.exists():
            raise FileNotFoundError(str(p))
        m = xgb.XGBRegressor()
        m.load_model(str(p))
        models[dt] = m
    return meta, models


def _forecast_iterative(
    history: pd.DataFrame,
    models: Dict[str, object],
    horizon_start: pd.Timestamp,
    horizon_end: pd.Timestamp,
    feature_cols: List[str],
    target_col: str = "y",
) -> pd.DataFrame:
    hist = history.sort_values("datetime").copy()
    hist["day_type"] = _day_type_row(hist)

    fut = pd.DataFrame({"datetime": pd.date_range(horizon_start, horizon_end, freq="H")})
    fut = fut[fut["datetime"] < horizon_end].copy()
    fut = _ensure_time_features(fut, "datetime")
    fut["day_type"] = _day_type_row(fut)

    full = pd.concat([hist.assign(_is_future=0), fut.assign(_is_future=1, **{target_col: np.nan})], ignore_index=True)
    full = full.sort_values("datetime").reset_index(drop=True)

    base_feature_cols = [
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

    idx_future = full.index[full["_is_future"] == 1].to_numpy()
    for i in idx_future:
        window_df = full.loc[:i, ["datetime", target_col] + base_feature_cols + ["day_type"]].copy()
        window_df = _add_lag_rolling_features(window_df, time_col="datetime", target_col=target_col)
        row = window_df.iloc[-1]
        if "all" in models:
            model = models["all"]
        else:
            dt = row["day_type"]
            model = models.get(dt)
            if model is None:
                raise RuntimeError(f"缺少 day_type={dt} 的模型")
        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}]).apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = float(model.predict(X_row)[0])
        full.at[i, target_col] = pred

    out = full[full["_is_future"] == 1].copy()
    out = out.rename(columns={target_col: "price_da_pred"})
    return out[["datetime", "day_type", "price_da_pred"]]


def main() -> None:
    args = _parse_args()

    hist_path = Path(args.history)
    if not hist_path.is_absolute():
        hist_path = project_root / hist_path
    df0 = _read_table(hist_path)

    time_col = _pick_col(df0, args.time_col, ["datetime", "时间", "date_time"])
    target_col_src = _pick_col(df0, args.target_col, ["日前电价", "��ǰ���", "day_ahead_price", "price_da_true"])

    df = df0[[time_col, target_col_src]].rename(columns={time_col: "datetime", target_col_src: "y"}).copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["datetime", "y"]).sort_values("datetime")

    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = project_root / model_dir
    meta, models = _load_models(model_dir)

    from src.utils.data_latency import compute_d_minus_cutoff

    ref = pd.Timestamp(args.reference_date).normalize()
    cutoff = compute_d_minus_cutoff(
        reference_time=ref,
        latency_days=float(meta.get("latency_days", 5.0)),
        cutoff_hour=int(meta.get("cutoff_hour", 12)),
        tz=None,
    )
    df = df[df["datetime"] <= cutoff].copy()
    if df.empty:
        raise RuntimeError(f"截至 cutoff={cutoff} 无可用历史数据。")

    df = _ensure_time_features(df, "datetime")
    df = _add_lag_rolling_features(df, time_col="datetime", target_col="y")
    # 丢弃早期缺滞后/滚动特征的行
    df = df.sort_values("datetime").iloc[28 * 24 :].copy()

    feature_cols = list(meta["feature_cols"])
    horizon_start = ref + pd.Timedelta(days=1)
    horizon_end = horizon_start + pd.Timedelta(hours=96)

    preds = _forecast_iterative(
        history=df[["datetime", "y", *feature_cols]].copy(),
        models=models,
        horizon_start=horizon_start,
        horizon_end=horizon_end,
        feature_cols=feature_cols,
        target_col="y",
    )
    preds["reference_date"] = ref.strftime("%Y-%m-%d")

    if bool(args.calc_metrics):
        # 把真值从历史表按 datetime 取出来，计算 D+1~D+4 四天指标
        try_cols = ["日前电价", "��ǰ���", "day_ahead_price", "price_da_true", "price_da_true_daily_mean", "price_da_true"]
        true_col = None
        for c in try_cols:
            if c in df0.columns:
                true_col = c
                break
        if true_col is None:
            # df0 没有原始真值列时直接退出（避免 KeyError）
            print("calc_metrics=true 但未找到可用真值列，跳过指标计算。")
        else:
            # 取预测窗口内真值
            horizon_mask = (df["datetime"] >= horizon_start) & (df["datetime"] < horizon_end)
            df_true_win = df0[[time_col, true_col]].copy()
            df_true_win = df_true_win.rename(columns={time_col: "datetime", true_col: "y_true"})
            df_true_win["datetime"] = pd.to_datetime(df_true_win["datetime"])
            df_true_win["y_true"] = pd.to_numeric(df_true_win["y_true"], errors="coerce")
            df_true_win = df_true_win.dropna(subset=["datetime", "y_true"])
            df_true_win = df_true_win[(df_true_win["datetime"] >= horizon_start) & (df_true_win["datetime"] < horizon_end)].copy()

            pred_win = preds[["datetime", "price_da_pred"]].copy()
            pred_win["datetime"] = pd.to_datetime(pred_win["datetime"])
            merged = pred_win.merge(df_true_win, on="datetime", how="left")

            # 总体 + 按日 D+1..D+4
            all_metrics = _reg_metrics(merged["y_true"].values, merged["price_da_pred"].values)
            daily_rows = []
            for di in range(4):
                day_start = (ref + pd.Timedelta(days=di + 1)).normalize()
                day_end = day_start + pd.Timedelta(days=1)
                mday = merged[(merged["datetime"] >= day_start) & (merged["datetime"] < day_end)].copy()
                daily_rows.append({"target_day": f"D+{di+1}", **_reg_metrics(mday["y_true"].values, mday["price_da_pred"].values)})

            # 输出 CSV
            metrics_dir = project_root / "outputs" / "metrics" / "price"
            metrics_dir.mkdir(parents=True, exist_ok=True)
            stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            metrics_path = metrics_dir / f"price_xgb_hourly_singlemodel_dplus1_dplus4_metrics_{ref.strftime('%Y%m%d')}_{stamp}.csv"
            out_df = pd.DataFrame(
                [{"scope": "overall", "target_day": "overall", **all_metrics}] + daily_rows
            )
            out_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
            print(f"saved_metrics={metrics_path}")

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = project_root / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = project_root / "outputs" / "predictions" / "price"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"price_xgb_hourly_pred_{ref.strftime('%Y%m%d')}_{stamp}.csv"

    preds.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(str(out_path))


if __name__ == "__main__":
    main()

