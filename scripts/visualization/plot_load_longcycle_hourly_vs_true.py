#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
回测方式生成“预测 vs 真实”折线对比图（小时级长周期模型）。

做法：
- 选定历史预测日 D（--date），训练数据仅使用截至 D-5 12:00 的历史
- 按四类日型训练 4 个 LightGBM 模型
- 预测 [D, D + horizon_days) 的逐小时负荷
- 与真实小时负荷（由 market_features.parquet 聚合得到）做对比并绘图
"""

import sys
from pathlib import Path
import argparse
from typing import Dict, List, Tuple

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


# 中文显示
rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


DAYTYPE_WORKDAY = "workday"
DAYTYPE_SAT = "saturday"
DAYTYPE_SUN = "sunday"
DAYTYPE_HOLIDAY = "holiday"


def _day_type_row(df: pd.DataFrame) -> pd.Series:
    dt = pd.Series(np.full(len(df), DAYTYPE_WORKDAY, dtype=object), index=df.index)
    dt[df["weekday"] == 5] = DAYTYPE_SAT
    dt[df["weekday"] == 6] = DAYTYPE_SUN
    dt[df["is_holiday"] == 1] = DAYTYPE_HOLIDAY
    return dt


def _to_hourly(df_15m: pd.DataFrame, time_col: str, target_col: str, agg: str = "mean") -> pd.DataFrame:
    out = df_15m.copy()
    out[time_col] = pd.to_datetime(out[time_col])
    out["datetime_hour"] = out[time_col].dt.floor("H")

    if agg == "mean":
        y = out.groupby("datetime_hour")[target_col].mean()
    elif agg == "sum":
        y = out.groupby("datetime_hour")[target_col].sum()
    else:
        raise ValueError(f"hourly_agg 仅支持 mean/sum，收到: {agg}")

    dfh = y.reset_index().rename(columns={"datetime_hour": "datetime", target_col: target_col})
    dfh["year"] = dfh["datetime"].dt.year
    dfh["month"] = dfh["datetime"].dt.month
    dfh["day"] = dfh["datetime"].dt.day
    dfh["weekday"] = dfh["datetime"].dt.dayofweek
    dfh["hour"] = dfh["datetime"].dt.hour
    dfh["day_of_year"] = dfh["datetime"].dt.dayofyear
    dfh["week_of_year"] = dfh["datetime"].dt.isocalendar().week.astype(int)
    dfh["season"] = dfh["month"] % 12 // 3 + 1

    import holidays

    years = range(int(dfh["year"].min()), int(dfh["year"].max()) + 2)
    china_holidays = holidays.China(years=years)
    dfh["is_holiday"] = dfh["datetime"].dt.date.isin(china_holidays).astype(int)
    dfh["is_weekend"] = (dfh["weekday"] >= 5).astype(int)
    dfh["is_workday"] = ((dfh["weekday"] < 5) & (dfh["is_holiday"] == 0)).astype(int)
    dfh["day_type"] = _day_type_row(dfh)
    return dfh


def _add_lag_roll(dfh: pd.DataFrame, target_col: str) -> pd.DataFrame:
    out = dfh.sort_values("datetime").copy()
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

    # 先生成基础特征（时间 + 节假日）
    fut["year"] = fut["datetime"].dt.year
    fut["month"] = fut["datetime"].dt.month
    fut["day"] = fut["datetime"].dt.day
    fut["weekday"] = fut["datetime"].dt.dayofweek
    fut["hour"] = fut["datetime"].dt.hour
    fut["day_of_year"] = fut["datetime"].dt.dayofyear
    fut["week_of_year"] = fut["datetime"].dt.isocalendar().week.astype(int)
    fut["season"] = fut["month"] % 12 // 3 + 1

    import holidays

    years = range(int(fut["year"].min()), int(fut["year"].max()) + 2)
    china_holidays = holidays.China(years=years)
    fut["is_holiday"] = fut["datetime"].dt.date.isin(china_holidays).astype(int)
    fut["is_weekend"] = (fut["weekday"] >= 5).astype(int)
    fut["is_workday"] = ((fut["weekday"] < 5) & (fut["is_holiday"] == 0)).astype(int)
    fut["day_type"] = _day_type_row(fut)

    # 拼接序列，滚动逐点预测
    full = pd.concat([hist.assign(_is_future=0), fut.assign(_is_future=1, **{target_col: np.nan})], ignore_index=True)
    full = full.sort_values("datetime").reset_index(drop=True)
    idx_future = full.index[full["_is_future"] == 1].to_numpy()

    for i in idx_future:
        window = full.loc[:i].copy()
        window = _add_lag_roll(window, target_col=target_col)
        row = window.iloc[-1]
        day_type = row["day_type"]
        model = models[day_type]
        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}])
        X_row = X_row.apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = float(model.predict(X_row, num_iteration=model.best_iteration)[0])
        full.at[i, target_col] = pred

    out = full[full["_is_future"] == 1].copy()
    out = out.rename(columns={target_col: "load_pred"})
    return out[["datetime", "day_type", "load_pred"]]


def main():
    setup_logger()

    parser = argparse.ArgumentParser(description="长周期小时级模型回测：预测 vs 真实折线图")
    parser.add_argument("--config", default="configs/training/load_longcycle_hourly.yaml", help="配置文件路径")
    parser.add_argument("--date", required=True, help="回测预测日 D（YYYY-MM-DD），预测区间从 D 00:00 开始")
    parser.add_argument("--horizon_days", type=int, default=14, help="回测预测天数（默认 14 天）")
    args = parser.parse_args()

    cfg = load_config(project_root / args.config)
    features_cfg = cfg.get("features", {})
    training_cfg = cfg.get("training", {})
    out_cfg = cfg.get("output", {})
    lgb_cfg = cfg.get("lightgbm", {})

    time_col = training_cfg.get("time_column", "datetime")
    target_col = training_cfg.get("target_column", "load")
    latency_days = float(training_cfg.get("data_latency_days", 5))
    cutoff_hour = int(training_cfg.get("cutoff_hour", 12))
    val_ratio = float(training_cfg.get("val_ratio", 0.2))
    seed = int(training_cfg.get("random_seed", 42))
    hourly_agg = str(training_cfg.get("hourly_agg", "mean"))

    d = pd.Timestamp(args.date).normalize()
    horizon_start = d
    horizon_end = d + pd.Timedelta(days=int(args.horizon_days))

    # 读取 15min 特征/负荷
    market_path = project_root / features_cfg.get(
        "market_features_path", "processed/features_engineered/load/market_features.parquet"
    )
    logger.info(f"读取数据: {market_path}")
    df15 = pd.read_parquet(market_path)
    df15[time_col] = pd.to_datetime(df15[time_col])

    # 真实值（小时级）用于对比：直接用全量数据聚合，再切片 horizon
    dfh_true_all = _to_hourly(df15, time_col=time_col, target_col=target_col, agg=hourly_agg)
    dfh_true = dfh_true_all[(dfh_true_all["datetime"] >= horizon_start) & (dfh_true_all["datetime"] < horizon_end)].copy()
    if dfh_true.empty:
        raise ValueError("该 horizon 区间内无真实数据，请换一个更早的 --date 或缩短 horizon_days")

    # 训练数据：截至 D-5 12:00
    df15_train = apply_latency_cutoff_by_reference(
        df=df15,
        time_col=time_col,
        reference_time=d,  # 以 D 为参考
        latency_days=latency_days,
        cutoff_hour=cutoff_hour,
        desc="回测训练数据",
    )
    dfh_train = _to_hourly(df15_train, time_col=time_col, target_col=target_col, agg=hourly_agg)
    dfh_train = _add_lag_roll(dfh_train, target_col=target_col)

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

    # 去掉初期历史不足行
    dfh_train = dfh_train.sort_values("datetime").iloc[7 * 24 :].copy()

    # 分日型训练 4 个模型
    models: Dict[str, lgb.Booster] = {}
    for day_type in [DAYTYPE_WORKDAY, DAYTYPE_SAT, DAYTYPE_SUN, DAYTYPE_HOLIDAY]:
        sub = dfh_train[dfh_train["day_type"] == day_type].dropna(subset=[target_col]).copy()
        if len(sub) == 0:
            raise ValueError(f"日型 {day_type} 无训练样本，请换一个 --date（确保 D-5 截断后仍有历史覆盖）")
        logger.info(f"训练日型模型: {day_type}, n={len(sub)}")
        models[day_type] = _train_one(sub, feature_cols, target_col, val_ratio, lgb_cfg, seed)

    # 预测 horizon
    history_for_pred = dfh_true_all[dfh_true_all["datetime"] < horizon_start].copy()
    history_for_pred = _add_lag_roll(history_for_pred, target_col=target_col)
    preds = _predict_horizon(history_for_pred, models, feature_cols, target_col, horizon_start, horizon_end)

    # 合并并计算简单指标
    merged = dfh_true[["datetime", target_col, "day_type"]].merge(preds, on=["datetime", "day_type"], how="inner")
    merged = merged.rename(columns={target_col: "load_true"})
    if merged.empty:
        raise ValueError("合并后为空：预测与真实时间轴未对齐，请检查数据频率或 time_col")

    mae = float(np.mean(np.abs(merged["load_true"].values - merged["load_pred"].values)))
    rmse = float(np.sqrt(np.mean((merged["load_true"].values - merged["load_pred"].values) ** 2)))
    logger.info(f"回测区间 MAE={mae:.2f}, RMSE={rmse:.2f} (n={len(merged)})")

    # 输出 CSV + 折线图
    vis_dir = project_root / "outputs" / "visualizations" / "load_longcycle_hourly"
    vis_dir.mkdir(parents=True, exist_ok=True)
    stamp = d.strftime("%Y%m%d")
    csv_path = vis_dir / f"backtest_{stamp}_H{args.horizon_days}d.csv"
    merged.to_csv(csv_path, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(merged["datetime"], merged["load_true"], label="真实值", linewidth=1.6, color="#2c3e50")
    ax.plot(merged["datetime"], merged["load_pred"], label="预测值", linewidth=1.6, color="#e67e22")
    ax.set_title(f"长周期小时级回测：预测 vs 真实（D={args.date}，区间 {args.horizon_days} 天）\nMAE={mae:.1f}  RMSE={rmse:.1f}", fontsize=12)
    ax.set_xlabel("时间")
    ax.set_ylabel("负荷")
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

