#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
交付版：加载已保存模型（不训练）预测未来 N 个月逐小时日前电价。

特点：
- 输入只需要历史小时数据（至少包含 datetime + 目标列）
- 依照同样的特征生成逻辑（lag_7d/14d/28d + rolling）
- 迭代式逐小时预测，输出未来区间每个时间点的 price_da_pred
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import lightgbm as lgb

from src.features.price_external_hourly import merge_external_hourly_features


DAYTYPE_WORKDAY = "workday"
DAYTYPE_SAT = "saturday"
DAYTYPE_SUN = "sunday"
DAYTYPE_HOLIDAY = "holiday"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict-only: longcycle hourly day-ahead price")
    p.add_argument("--history", required=True, help="历史数据文件路径（CSV/Parquet），含 datetime 与目标列")
    p.add_argument("--time_col", default="", help="时间列名，默认从 manifest.json 读取")
    p.add_argument("--target_col", default="", help="目标列名（日前电价）；为空则按候选列自动匹配")
    p.add_argument("--horizon_months", type=int, default=3, help="预测未来月数（默认3）")
    p.add_argument("--start", default="", help="预测起点（YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS）；默认今天00:00")
    p.add_argument("--models_dir", default="", help="模型目录（包含4个day_type模型）；默认优先使用 bundle/models/current/")
    p.add_argument("--out", default="", help="输出预测CSV路径；为空则写入 bundle/predictions/ 自动命名")
    return p.parse_args()


def _load_manifest(bundle_dir: Path) -> dict:
    return json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))


def _load_meta(models_dir: Path) -> dict:
    p = models_dir / "meta.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in [".parquet"]:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _pick_target_col(df: pd.DataFrame, target_col: str, candidates: List[str]) -> str:
    if target_col and target_col in df.columns:
        return target_col
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"找不到目标列。target_col={target_col}，候选={candidates}，实际列={list(df.columns)[:30]}")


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
    out["lag_7d"] = out[target_col].shift(7 * 24)
    out["lag_14d"] = out[target_col].shift(14 * 24)
    out["lag_28d"] = out[target_col].shift(28 * 24)
    out["roll_mean_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).mean().shift(1)
    out["roll_mean_30d"] = out[target_col].rolling(window=30 * 24, min_periods=7 * 24).mean().shift(1)
    out["roll_std_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).std().shift(1)
    return out


def _load_models(models_dir: Path, model_files: Dict[str, str]) -> Dict[str, lgb.Booster]:
    out: Dict[str, lgb.Booster] = {}
    for day_type, fname in model_files.items():
        p = models_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"缺少模型文件：{p}")
        out[day_type] = lgb.Booster(model_file=str(p))
    return out


def _forecast_iterative(
    history: pd.DataFrame,
    models: Dict[str, lgb.Booster],
    horizon_start: pd.Timestamp,
    horizon_end: pd.Timestamp,
    target_col: str,
    feature_cols: List[str],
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
        day_type = row["day_type"]
        model = models.get(day_type)
        if model is None:
            raise RuntimeError(f"缺少 day_type={day_type} 的模型")
        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}])
        X_row = X_row.apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = float(model.predict(X_row)[0])
        full.at[i, target_col] = pred

    out = full[full["_is_future"] == 1].copy()
    out = out.rename(columns={target_col: "price_da_pred"})
    out["date"] = out["datetime"].dt.date.astype(str)
    out["hour"] = out["datetime"].dt.hour.astype(int)
    out["weekday"] = out["datetime"].dt.dayofweek.astype(int)
    out["is_holiday"] = out["is_holiday"].astype(int)
    out["is_workday"] = out["is_workday"].astype(int)
    return out[["datetime", "date", "hour", "weekday", "is_workday", "is_holiday", "day_type", "price_da_pred"]]


def main() -> None:
    args = _parse_args()
    project_root = Path(__file__).resolve().parent.parent
    bundle_dir = project_root / "price_longcycle_hourly_bundle"
    manifest = _load_manifest(bundle_dir)

    history_path = Path(args.history)
    if not history_path.is_absolute():
        history_path = project_root / history_path
    df = _read_table(history_path)

    time_col = args.time_col or manifest.get("time_col", "datetime")
    if time_col not in df.columns:
        raise ValueError(f"历史数据缺少时间列：{time_col}")

    target_col = _pick_target_col(df, args.target_col, manifest.get("target_col_candidates", []))
    df = df.rename(columns={time_col: "datetime", target_col: "target"}).copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.dropna(subset=["datetime", "target"]).sort_values("datetime")

    # 特征与 day_type
    df = _ensure_time_features(df, "datetime")
    df = merge_external_hourly_features(df, project_root, time_col="datetime")
    df = df.rename(columns={"target": "y"}).copy()
    df = _add_lag_rolling_features(df, time_col="datetime", target_col="y")

    base_feature_cols = manifest["feature_spec"]["base_feature_cols"]
    lag_roll_cols = manifest["feature_spec"]["lag_roll_cols"]
    feature_cols = base_feature_cols + lag_roll_cols

    models_dir = Path(args.models_dir) if args.models_dir else (bundle_dir / "models" / "current")
    if not models_dir.is_absolute():
        models_dir = project_root / models_dir
    meta = _load_meta(models_dir)

    models = _load_models(models_dir, manifest["model_files"])

    horizon_months = int(np.clip(args.horizon_months, 1, 3))
    horizon_start = pd.Timestamp(args.start).normalize() if args.start else pd.Timestamp.today().normalize()
    horizon_end = horizon_start + pd.DateOffset(months=horizon_months)

    feature_cols = meta.get("feature_cols", feature_cols)
    keep_cols = ["datetime", "y", *base_feature_cols]
    ext_cols = [c for c in df.columns if "__" in str(c)]
    keep_cols += ext_cols
    preds = _forecast_iterative(
        history=df[keep_cols].rename(columns={"y": "target"}).copy(),
        models=models,
        horizon_start=horizon_start,
        horizon_end=horizon_end,
        target_col="target",
        feature_cols=feature_cols,
    )

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = project_root / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = bundle_dir / "predictions"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"pred_{horizon_start.strftime('%Y%m%d')}_M{horizon_months}_{stamp}.csv"

    preds.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(str(out_path))


if __name__ == "__main__":
    main()

