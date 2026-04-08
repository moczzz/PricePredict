#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
回测方式生成“电价预测 vs 真实”折线对比图（长周期小时级模型）。

流程：
- 指定历史预测日 D（--date）
- 训练数据仅使用截至 D-5 12:00 的历史
- 按四类日型训练 4 个 LightGBM 模型（工作日/周六/周日/节假日）
- 预测 [D, D + horizon_days) 的逐小时日前电价
- 与真实日前电价做对比并绘图
"""

import sys
from pathlib import Path
import argparse
from typing import Dict, List

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from loguru import logger
import lightgbm as lgb

from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.data_latency import apply_latency_cutoff_by_reference


rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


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


def _add_lag_roll(df: pd.DataFrame, time_col: str, target_col: str) -> pd.DataFrame:
    out = df.sort_values(time_col).copy()
    out["lag_7d"] = out[target_col].shift(7 * 24)
    out["lag_14d"] = out[target_col].shift(14 * 24)
    out["lag_28d"] = out[target_col].shift(28 * 24)
    out["roll_mean_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).mean().shift(1)
    out["roll_mean_30d"] = out[target_col].rolling(window=30 * 24, min_periods=7 * 24).mean().shift(1)
    out["roll_std_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).std().shift(1)
    return out


def _train_one(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    val_ratio: float,
    lgb_cfg: Dict,
    seed: int,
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

    dtrain = lgb.Dataset(X_train, label=y_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    callbacks = [lgb.log_evaluation(period=200)]
    if early > 0:
        callbacks.insert(0, lgb.early_stopping(early, verbose=False))

    return lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )


def _predict_horizon(
    history: pd.DataFrame,
    models: Dict[str, lgb.Booster],
    feature_cols: List[str],
    target_col: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    hist = history.sort_values("datetime").copy()
    fut = pd.DataFrame({"datetime": pd.date_range(start, end, freq="H")})
    fut = fut[fut["datetime"] < end].copy()
    fut = _ensure_time_features(fut, "datetime")
    fut["day_type"] = _day_type_row(fut)

    full = pd.concat([hist.assign(_is_future=0), fut.assign(_is_future=1, **{target_col: np.nan})], ignore_index=True)
    full = full.sort_values("datetime").reset_index(drop=True)
    idx_future = full.index[full["_is_future"] == 1].to_numpy()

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

    for i in idx_future:
        window = full.loc[:i, ["datetime", target_col] + base_feature_cols + ["day_type"]].copy()
        window = _add_lag_roll(window, "datetime", target_col)
        row = window.iloc[-1]
        model = models[row["day_type"]]
        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}])
        X_row = X_row.apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = float(model.predict(X_row, num_iteration=model.best_iteration)[0])
        full.at[i, target_col] = pred

    out = full[full["_is_future"] == 1].copy()
    out = out.rename(columns={target_col: "price_da_pred"})
    return out[["datetime", "day_type", "price_da_pred"]]


def main():
    setup_logger()

    parser = argparse.ArgumentParser(description="长周期小时级电价回测：预测 vs 真实折线图")
    parser.add_argument("--config", default="configs/training/price_longcycle_hourly.yaml", help="配置文件路径")
    parser.add_argument("--date", required=True, help="回测预测日 D（YYYY-MM-DD），预测区间从 D 00:00 开始")
    parser.add_argument("--horizon_days", type=int, default=14, help="回测预测天数（默认 14 天）")
    args = parser.parse_args()

    cfg = load_config(project_root / args.config)
    data_cfg = cfg.get("data", {})
    training_cfg = cfg.get("training", {})
    lgb_cfg = cfg.get("lightgbm", {})

    time_col = training_cfg.get("time_column", "datetime")
    target_col = training_cfg.get("target_column", "日前电价")
    latency_days = float(training_cfg.get("data_latency_days", 5))
    cutoff_hour = int(training_cfg.get("cutoff_hour", 12))
    val_ratio = float(training_cfg.get("val_ratio", 0.2))
    seed = int(training_cfg.get("random_seed", 42))

    d = pd.Timestamp(args.date).normalize()
    horizon_start = d
    horizon_end = d + pd.Timedelta(days=int(args.horizon_days))

    price_path = project_root / data_cfg.get("price_hourly_path", "processed/price_data/price_cleaned.parquet")
    logger.info(f"读取数据: {price_path}")
    df = pd.read_parquet(price_path)
    df[time_col] = pd.to_datetime(df[time_col])

    if target_col not in df.columns:
        raise ValueError(f"数据缺少目标列: {target_col}")

    # 真实值：切片 horizon
    df_true = df[(df[time_col] >= horizon_start) & (df[time_col] < horizon_end)].copy()
    if df_true.empty:
        raise ValueError("该 horizon 区间内无真实数据，请换更早的 --date 或缩短 horizon_days")
    df_true = _ensure_time_features(df_true, time_col)
    df_true["day_type"] = _day_type_row(df_true)

    # 训练数据：截至 D-5 12:00
    df_train = apply_latency_cutoff_by_reference(
        df=df,
        time_col=time_col,
        reference_time=d,
        latency_days=latency_days,
        cutoff_hour=cutoff_hour,
        desc="电价回测训练数据",
    )
    df_train = _ensure_time_features(df_train, time_col)
    df_train["day_type"] = _day_type_row(df_train)
    df_train = _add_lag_roll(df_train, time_col, target_col)
    df_train = df_train.sort_values("datetime").iloc[7 * 24 :].dropna(subset=[target_col]).copy()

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
    for day_type in [DAYTYPE_WORKDAY, DAYTYPE_SAT, DAYTYPE_SUN, DAYTYPE_HOLIDAY]:
        sub = df_train[df_train["day_type"] == day_type].copy()
        if len(sub) == 0:
            raise ValueError(f"日型 {day_type} 无训练样本，请换一个 --date")
        logger.info(f"训练日型模型: {day_type}, n={len(sub)}")
        models[day_type] = _train_one(sub, feature_cols, target_col, val_ratio, lgb_cfg, seed)

    # 预测 horizon（历史用真实到 D 之前）
    hist = df[df[time_col] < horizon_start].copy()
    hist = _ensure_time_features(hist, time_col)
    hist["day_type"] = _day_type_row(hist)
    hist = _add_lag_roll(hist, time_col, target_col)

    preds = _predict_horizon(hist, models, feature_cols, target_col, horizon_start, horizon_end)

    merged = df_true[["datetime", target_col, "day_type"]].merge(preds, on=["datetime", "day_type"], how="inner")
    merged = merged.rename(columns={target_col: "price_da_true"})
    if merged.empty:
        raise ValueError("合并后为空：预测与真实时间轴未对齐")

    y_true = merged["price_da_true"].astype(float).values
    y_pred = merged["price_da_pred"].astype(float).values
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = np.clip(np.abs(y_true), 1e-6, None)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)
    logger.info(f"回测区间 MAE={mae:.4f}, RMSE={rmse:.4f}, MAPE={mape:.2f}% (n={len(merged)})")

    vis_dir = project_root / "outputs" / "visualizations" / "price_longcycle_hourly"
    vis_dir.mkdir(parents=True, exist_ok=True)
    stamp = d.strftime("%Y%m%d")
    csv_path = vis_dir / f"backtest_{stamp}_H{args.horizon_days}d.csv"
    merged.to_csv(csv_path, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(merged["datetime"], merged["price_da_true"], label="真实值(日前电价)", linewidth=1.6, color="#2c3e50")
    ax.plot(merged["datetime"], merged["price_da_pred"], label="预测值(日前电价)", linewidth=1.6, color="#e67e22")
    ax.set_title(
        f"电价长周期小时级回测：预测 vs 真实（D={args.date}，区间 {args.horizon_days} 天）\n"
        f"MAPE={mape:.2f}%  MAE={mae:.4f}  RMSE={rmse:.4f}",
        fontsize=12,
    )
    ax.set_xlabel("时间")
    ax.set_ylabel("日前电价")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    png_path = vis_dir / f"backtest_{stamp}_H{args.horizon_days}d.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"已保存对比数据: {csv_path}")
    logger.info(f"已保存折线图: {png_path}")


if __name__ == "__main__":
    main()

