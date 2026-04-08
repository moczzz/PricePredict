#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
按月份评估“长周期小时级日前电价模型”在 2025 年的 MAPE。

评估方式（与项目回测逻辑一致）：
- 对每个月的月初 D（YYYY-MM-01）作为预测起点
- 训练数据仅使用截至 D-5 12:00 的历史（data_latency_days=5, cutoff_hour=12）
- 按 day_type（workday/saturday/sunday/holiday）分别训练 4 个 LightGBM
- 迭代方式预测该月逐小时日前电价，并与真实值对比，计算月度 MAPE（百分比）

输出：
- outputs/metrics/price_longcycle_hourly/mape_by_month_2025.csv
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import load_config
from src.utils.data_latency import apply_latency_cutoff_by_reference


DAYTYPE_WORKDAY = "workday"
DAYTYPE_SAT = "saturday"
DAYTYPE_SUN = "sunday"
DAYTYPE_HOLIDAY = "holiday"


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


def _train_one_model(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    val_ratio: float,
    lgb_cfg: Dict,
    seed: int,
    sample_weight=None,
) -> lgb.Booster:
    df = df.sort_values("datetime")
    n = len(df)
    n_train = int(n * (1 - val_ratio))
    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train:]

    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df[target_col].values
    X_val = val_df[feature_cols].fillna(0)
    y_val = val_df[target_col].values

    params = {
        "learning_rate": lgb_cfg.get("learning_rate", 0.03),
        "num_leaves": int(lgb_cfg.get("num_leaves", 127)),
        "max_depth": int(lgb_cfg.get("max_depth", -1)),
        "feature_fraction": float(lgb_cfg.get("feature_fraction", 0.9)),
        "bagging_fraction": float(lgb_cfg.get("bagging_fraction", 0.9)),
        "bagging_freq": int(lgb_cfg.get("bagging_freq", 4)),
        "objective": lgb_cfg.get("objective", "regression"),
        "metric": lgb_cfg.get("metric", "rmse"),
        "seed": int(seed),
        "verbose": -1,
    }
    num_boost_round = int(lgb_cfg.get("n_estimators", 4000))
    early = int(lgb_cfg.get("early_stopping_rounds", 200))

    if sample_weight is not None:
        sw = np.asarray(sample_weight).reshape(-1)
        w_train = sw[:n_train]
    else:
        w_train = None

    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    callbacks = []
    if early > 0 and len(val_df) > 0:
        callbacks.append(lgb.early_stopping(early, verbose=False))

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )
    return model


def _forecast_iterative(
    history: pd.DataFrame,
    models: Dict[str, lgb.Booster],
    horizon_start: pd.Timestamp,
    horizon_end: pd.Timestamp,
    target_col: str,
) -> pd.DataFrame:
    hist = history.sort_values("datetime").copy()
    hist = hist[
        [
            "datetime",
            target_col,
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
    ]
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
    lag_roll_cols = ["lag_7d", "lag_14d", "lag_28d", "roll_mean_7d", "roll_mean_30d", "roll_std_7d"]
    feature_cols = base_feature_cols + lag_roll_cols

    idx_future = full.index[full["_is_future"] == 1].to_numpy()
    for i in idx_future:
        window_df = full.loc[:i, ["datetime", target_col] + base_feature_cols + ["day_type"]].copy()
        window_df = _add_lag_rolling_features(window_df, time_col="datetime", target_col=target_col)
        row = window_df.iloc[-1]
        model = models.get(row["day_type"])
        if model is None:
            raise RuntimeError(f"缺少 day_type={row['day_type']} 的模型")
        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}])
        X_row = X_row.apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = float(model.predict(X_row, num_iteration=model.best_iteration)[0])
        full.at[i, target_col] = pred

    out = full[full["_is_future"] == 1].copy()
    out = out.rename(columns={target_col: "price_da_pred"})
    return out[["datetime", "day_type", "price_da_pred"]]


def _pick_target_col(df: pd.DataFrame, preferred: str) -> str:
    for c in (preferred, "日前电价", "��ǰ���", "day_ahead_price"):
        if c in df.columns:
            return c
    raise ValueError(f"找不到日前电价列，尝试过：{[preferred,'日前电价','��ǰ���','day_ahead_price']}")


def _mape_percent(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.clip(np.abs(y_true), 1e-6, None)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def main() -> None:
    cfg_path = project_root / "configs" / "training" / "price_longcycle_hourly.yaml"
    cfg = load_config(cfg_path)

    data_cfg = cfg.get("data", {})
    training_cfg = cfg.get("training", {})
    lgb_cfg = cfg.get("lightgbm", {})

    time_col = training_cfg.get("time_column", "datetime")
    target_col_pref = training_cfg.get("target_column", "日前电价")
    latency_days = float(training_cfg.get("data_latency_days", 5))
    cutoff_hour = int(training_cfg.get("cutoff_hour", 12))
    val_ratio = float(training_cfg.get("val_ratio", 0.2))
    seed = int(training_cfg.get("random_seed", 42))
    holiday_use_all = bool(training_cfg.get("holiday_model_use_all_samples", True))
    holiday_w = float(training_cfg.get("holiday_sample_weight", 5.0))
    non_holiday_w = float(training_cfg.get("non_holiday_sample_weight", 1.0))

    price_path = project_root / data_cfg.get("price_hourly_path", "processed/price_data/price_cleaned.parquet")
    df = pd.read_parquet(price_path)
    if df.empty:
        raise ValueError("price_cleaned.parquet 为空")
    if time_col not in df.columns:
        raise ValueError(f"数据缺少时间列：{time_col}")
    target_col = _pick_target_col(df, target_col_pref)

    df[time_col] = pd.to_datetime(df[time_col])

    results = []
    for month in range(1, 13):
        d = pd.Timestamp(year=2025, month=month, day=1).normalize()
        horizon_start = d
        horizon_end = (d + pd.offsets.MonthBegin(1)).normalize()

        # 训练数据截至 D-5 12:00
        df_train = apply_latency_cutoff_by_reference(
            df=df,
            time_col=time_col,
            reference_time=d,
            latency_days=latency_days,
            cutoff_hour=cutoff_hour,
            desc=f"2025-{month:02d} 训练数据",
        ).copy()

        df_train = _ensure_time_features(df_train, time_col=time_col)
        df_train["day_type"] = _day_type_row(df_train)
        df_train = _add_lag_rolling_features(df_train, time_col=time_col, target_col=target_col)

        # 真实值切片（该月）
        df_true = df[(df[time_col] >= horizon_start) & (df[time_col] < horizon_end)][[time_col, target_col]].copy()
        df_true = df_true.rename(columns={time_col: "datetime", target_col: "price_da_true"})
        df_true["datetime"] = pd.to_datetime(df_true["datetime"])

        if df_true.empty:
            results.append(
                dict(year=2025, month=month, n=0, mape=np.nan, note="no_true_data_in_month")
            )
            continue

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
        feature_cols = base_feature_cols + lag_roll_cols

        models: Dict[str, lgb.Booster] = {}
        for dt_name in [DAYTYPE_WORKDAY, DAYTYPE_SAT, DAYTYPE_SUN]:
            sub = df_train[df_train["day_type"] == dt_name].dropna(subset=[target_col]).copy()
            models[dt_name] = _train_one_model(
                sub,
                feature_cols=feature_cols,
                target_col=target_col,
                val_ratio=val_ratio,
                lgb_cfg=lgb_cfg,
                seed=seed,
            )

        # holiday：可选择用全量训练但加权
        if holiday_use_all:
            sub = df_train.dropna(subset=[target_col]).copy()
            sw = np.where(sub["day_type"].values == DAYTYPE_HOLIDAY, holiday_w, non_holiday_w)
            models[DAYTYPE_HOLIDAY] = _train_one_model(
                sub,
                feature_cols=feature_cols,
                target_col=target_col,
                val_ratio=val_ratio,
                lgb_cfg=lgb_cfg,
                seed=seed,
                sample_weight=sw,
            )
        else:
            sub = df_train[df_train["day_type"] == DAYTYPE_HOLIDAY].dropna(subset=[target_col]).copy()
            models[DAYTYPE_HOLIDAY] = _train_one_model(
                sub,
                feature_cols=feature_cols,
                target_col=target_col,
                val_ratio=val_ratio,
                lgb_cfg=lgb_cfg,
                seed=seed,
            )

        pred = _forecast_iterative(
            history=df_train.rename(columns={time_col: "datetime"}),
            models=models,
            horizon_start=horizon_start,
            horizon_end=horizon_end,
            target_col=target_col,
        )

        merged = pred.merge(df_true, on="datetime", how="inner").dropna(subset=["price_da_true", "price_da_pred"])
        if merged.empty:
            results.append(
                dict(year=2025, month=month, n=0, mape=np.nan, note="no_overlap_true_pred")
            )
            continue

        mape = _mape_percent(merged["price_da_true"].to_numpy(), merged["price_da_pred"].to_numpy())
        results.append(dict(year=2025, month=month, n=int(len(merged)), mape=float(mape), note="ok"))
        print(f"2025-{month:02d}: MAPE={mape:.3f}% (n={len(merged)})")

    out_df = pd.DataFrame(results).sort_values(["year", "month"])
    out_dir = project_root / "outputs" / "metrics" / "price_longcycle_hourly"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mape_by_month_2025.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(str(out_path))


if __name__ == "__main__":
    main()

