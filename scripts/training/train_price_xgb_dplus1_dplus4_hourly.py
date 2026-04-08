#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))


DAYTYPE_WORKDAY = "workday"
DAYTYPE_SAT = "saturday"
DAYTYPE_SUN = "sunday"
DAYTYPE_HOLIDAY = "holiday"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train hourly XGBoost for D+1~D+4 (96h) day-ahead price, with D-5 12:00 cutoff")
    p.add_argument("--data", default="processed/price_data/price_cleaned.parquet", help="小时级历史数据（CSV/Parquet）")
    p.add_argument("--reference_date", required=True, help="预测参考日 D（YYYY-MM-DD），用于 D-5 12:00 截断训练数据")
    p.add_argument("--time_col", default="", help="时间列名（为空则尝试 datetime）")
    p.add_argument(
        "--target_col",
        default="",
        help="目标列名（为空则按候选自动匹配：日前电价/��ǰ���/day_ahead_price/price_da_true）",
    )
    p.add_argument("--latency_days", type=float, default=5.0, help="数据滞后天数（默认5）")
    p.add_argument("--cutoff_hour", type=int, default=12, help="截止小时（默认12）")
    p.add_argument("--val_ratio", type=float, default=0.2, help="验证集占比（按时间切分）")
    p.add_argument("--single_model", action="store_true", help="不按日期类型拆分模型，训练/预测只用一个 XGB")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_root", default="models/price_models/xgb_dplus1_dplus4_hourly", help="模型输出目录根")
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
    # 近期滞后（更强的短期信息）
    out["lag_1d"] = out[target_col].shift(1 * 24)
    out["lag_2d"] = out[target_col].shift(2 * 24)
    out["lag_3d"] = out[target_col].shift(3 * 24)
    out["lag_7d"] = out[target_col].shift(7 * 24)
    out["lag_14d"] = out[target_col].shift(14 * 24)
    out["lag_28d"] = out[target_col].shift(28 * 24)
    # 近期滚动统计（严格 shift(1)，避免用到当前小时真实 y）
    out["roll_mean_1d"] = out[target_col].rolling(window=1 * 24, min_periods=12).mean().shift(1)
    out["roll_std_1d"] = out[target_col].rolling(window=1 * 24, min_periods=12).std().shift(1)
    out["roll_mean_3d"] = out[target_col].rolling(window=3 * 24, min_periods=24).mean().shift(1)
    out["roll_mean_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).mean().shift(1)
    out["roll_mean_30d"] = out[target_col].rolling(window=30 * 24, min_periods=7 * 24).mean().shift(1)
    out["roll_std_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).std().shift(1)
    return out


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


def _train_one(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    val_ratio: float,
    seed: int,
    sample_weight: np.ndarray | None = None,
):
    import xgboost as xgb

    d = df.sort_values("datetime").copy()
    n = len(d)
    n_train = int(n * (1 - float(val_ratio)))
    train_df = d.iloc[:n_train]
    val_df = d.iloc[n_train:]

    X_tr = train_df[feature_cols].fillna(0)
    y_tr = train_df[target_col].values
    X_va = val_df[feature_cols].fillna(0)
    y_va = val_df[target_col].values

    if sample_weight is not None:
        w = np.asarray(sample_weight).reshape(-1)
        w_tr = w[:n_train]
        w_va = w[n_train:]
    else:
        w_tr = None
        w_va = None

    model = xgb.XGBRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=int(seed),
        n_jobs=0,
    )
    model.fit(
        X_tr,
        y_tr,
        sample_weight=w_tr,
        eval_set=[(X_va, y_va)],
        sample_weight_eval_set=[w_va] if w_va is not None else None,
        verbose=False,
    )
    pred_va = model.predict(X_va) if len(val_df) else np.array([])
    m = _reg_metrics(y_va, pred_va) if len(pred_va) else {"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan")}
    m.update({"n_train": int(len(train_df)), "n_val": int(len(val_df))})
    return model, m


def main() -> None:
    args = _parse_args()
    np.random.seed(int(args.seed))
    single_model = bool(args.single_model)

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    df0 = _read_table(data_path)

    time_col = _pick_col(df0, args.time_col, ["datetime", "时间", "date_time"])
    target_col_src = _pick_col(df0, args.target_col, ["日前电价", "��ǰ���", "day_ahead_price", "price_da_true"])

    df0 = df0.rename(columns={time_col: "datetime", target_col_src: "y"}).copy()
    df0["datetime"] = pd.to_datetime(df0["datetime"])
    df0["y"] = pd.to_numeric(df0["y"], errors="coerce")
    df0 = df0.dropna(subset=["datetime", "y"]).sort_values("datetime")

    from src.utils.data_latency import apply_latency_cutoff_by_reference

    ref = pd.Timestamp(args.reference_date).normalize()
    df_train = apply_latency_cutoff_by_reference(
        df=df0,
        time_col="datetime",
        reference_time=ref,
        latency_days=float(args.latency_days),
        cutoff_hour=int(args.cutoff_hour),
        desc="小时级XGB训练数据",
    ).copy()

    df_train = _ensure_time_features(df_train, "datetime")
    df_train["day_type"] = _day_type_row(df_train)
    df_train = _add_lag_rolling_features(df_train, time_col="datetime", target_col="y")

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
    lag_roll_cols = ["lag_7d", "lag_14d", "lag_28d", "roll_mean_7d", "roll_mean_30d", "roll_std_7d"]
    lag_roll_cols = [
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
        "roll_mean_30d",
        "roll_std_7d",
    ]
    feature_cols = base_feature_cols + lag_roll_cols

    # 去掉历史不足段（至少 28 天滚动/滞后后再稳一点）
    df_train = df_train.sort_values("datetime").iloc[28 * 24 :].copy()
    df_train = df_train.dropna(subset=["y"])

    holiday_use_all = True
    holiday_w = 5.0
    non_holiday_w = 1.0

    models: Dict[str, object] = {}
    metrics_rows: List[dict] = []

    if single_model:
        # 单模型训练：不依赖 day_type 分拆
        model, m = _train_one(df_train, feature_cols, "y", float(args.val_ratio), int(args.seed))
        models["all"] = model
        metrics_rows.append({"day_type": "all", **m})
        model_files = {"all": "price_xgb_hourly_all.json"}
    else:
        for day_type in [DAYTYPE_WORKDAY, DAYTYPE_SAT, DAYTYPE_SUN, DAYTYPE_HOLIDAY]:
            if day_type == DAYTYPE_HOLIDAY and holiday_use_all:
                sub = df_train.copy()
                sw = np.where(sub["day_type"].values == DAYTYPE_HOLIDAY, holiday_w, non_holiday_w).astype(float)
                model, m = _train_one(sub, feature_cols, "y", float(args.val_ratio), int(args.seed), sample_weight=sw)
            else:
                sub = df_train[df_train["day_type"] == day_type].copy()
                model, m = _train_one(sub, feature_cols, "y", float(args.val_ratio), int(args.seed))
            models[day_type] = model
            metrics_rows.append({"day_type": day_type, **m})
        model_files = {
            DAYTYPE_WORKDAY: "price_xgb_hourly_workday.json",
            DAYTYPE_SAT: "price_xgb_hourly_saturday.json",
            DAYTYPE_SUN: "price_xgb_hourly_sunday.json",
            DAYTYPE_HOLIDAY: "price_xgb_hourly_holiday.json",
        }

    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = project_root / out_root
    version_dir = out_root / "versions" / stamp
    current_dir = out_root / "current"
    version_dir.mkdir(parents=True, exist_ok=True)
    if current_dir.exists():
        shutil.rmtree(current_dir)
    shutil.copytree(version_dir, current_dir)

    for dt, model in models.items():
        p_ver = version_dir / model_files[dt]
        p_cur = current_dir / model_files[dt]
        model.save_model(str(p_ver))
        model.save_model(str(p_cur))

    meta = {
        "reference_date": ref.strftime("%Y-%m-%d"),
        "latency_days": float(args.latency_days),
        "cutoff_hour": int(args.cutoff_hour),
        "val_ratio": float(args.val_ratio),
        "single_model": bool(single_model),
        "seed": int(args.seed),
        "feature_cols": feature_cols,
        "model_files": model_files,
    }
    (version_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (current_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_dir = project_root / "outputs" / "metrics" / "price"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / f"price_xgb_hourly_metrics_{stamp}.csv"
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False, encoding="utf-8-sig")

    print(f"saved_version_dir={version_dir}")
    print(f"saved_current_dir={current_dir}")
    print(f"saved_metrics={metrics_path}")


if __name__ == "__main__":
    main()

