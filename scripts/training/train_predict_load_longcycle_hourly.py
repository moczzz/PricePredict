#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
长周期负荷预测（小时级，未来 1-3 个月）：
- 每次运行以“预测日 D”为基准，只使用截至 D-5 12:00 的数据重新训练模型
- 按四类日型分别训练 4 个 LightGBM 模型：工作日 / 周六 / 周日 / 节假日
- 输出未来 horizon_months 的逐日逐小时预测结果
"""

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from loguru import logger

import lightgbm as lgb

from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.data_latency import apply_latency_cutoff_by_reference


DAYTYPE_WORKDAY = "workday"
DAYTYPE_SAT = "saturday"
DAYTYPE_SUN = "sunday"
DAYTYPE_HOLIDAY = "holiday"


def _to_hourly(df: pd.DataFrame, time_col: str, target_col: str, agg: str = "mean") -> pd.DataFrame:
    """把 15min 长表聚合到小时级（按 datetime 向下取整到小时）。"""
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col])
    out["datetime_hour"] = out[time_col].dt.floor("H")

    if agg == "mean":
        y = out.groupby("datetime_hour")[target_col].mean()
    elif agg == "sum":
        y = out.groupby("datetime_hour")[target_col].sum()
    else:
        raise ValueError(f"hourly_agg 仅支持 mean/sum，收到: {agg}")

    # 时间/节假日特征在原表已存在，但聚合后需要重新生成
    dfh = y.reset_index().rename(columns={"datetime_hour": "datetime", target_col: target_col})
    dfh["date"] = dfh["datetime"].dt.date.astype(str)
    dfh["year"] = dfh["datetime"].dt.year
    dfh["month"] = dfh["datetime"].dt.month
    dfh["day"] = dfh["datetime"].dt.day
    dfh["weekday"] = dfh["datetime"].dt.dayofweek
    dfh["hour"] = dfh["datetime"].dt.hour
    dfh["day_of_year"] = dfh["datetime"].dt.dayofyear
    dfh["week_of_year"] = dfh["datetime"].dt.isocalendar().week.astype(int)
    dfh["season"] = dfh["month"] % 12 // 3 + 1

    # 复用 holidays 库做节假日判定（与特征工程一致）
    import holidays

    years = range(int(dfh["year"].min()), int(dfh["year"].max()) + 2)
    china_holidays = holidays.China(years=years)
    dfh["is_holiday"] = dfh["datetime"].dt.date.isin(china_holidays).astype(int)
    dfh["is_weekend"] = (dfh["weekday"] >= 5).astype(int)
    dfh["is_workday"] = ((dfh["weekday"] < 5) & (dfh["is_holiday"] == 0)).astype(int)
    return dfh


def _day_type_row(df: pd.DataFrame) -> pd.Series:
    """为每行生成 day_type：holiday 优先，其次周六/周日，否则 workday。"""
    dt = pd.Series(np.full(len(df), DAYTYPE_WORKDAY, dtype=object), index=df.index)
    dt[df["weekday"] == 5] = DAYTYPE_SAT
    dt[df["weekday"] == 6] = DAYTYPE_SUN
    dt[df["is_holiday"] == 1] = DAYTYPE_HOLIDAY
    return dt


def _add_lag_rolling_features(dfh: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """小时级滞后/滚动特征（与 D-5 12:00 约束兼容：只使用历史值）。"""
    out = dfh.sort_values("datetime").copy()

    # 仅用相同小时的周周期/日周期更稳；这里用 7d/14d/28d 的同小时滞后
    out["lag_7d"] = out[target_col].shift(7 * 24)
    out["lag_14d"] = out[target_col].shift(14 * 24)
    out["lag_28d"] = out[target_col].shift(28 * 24)

    # 滚动统计（以小时为单位）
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
) -> Tuple[lgb.Booster, Dict[str, float]]:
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
        callbacks.insert(0, lgb.early_stopping(early, verbose=True))

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )

    pred = model.predict(X_val, num_iteration=model.best_iteration)
    mae = float(np.mean(np.abs(y_val - pred))) if len(y_val) else float("nan")
    rmse = float(np.sqrt(np.mean((y_val - pred) ** 2))) if len(y_val) else float("nan")
    denom = np.clip(np.abs(y_val), 1e-6, None)
    mape = float(np.mean(np.abs((y_val - pred) / denom)) * 100) if len(y_val) else float("nan")
    return model, {"MAE": mae, "RMSE": rmse, "MAPE": mape, "n_train": int(len(train_df)), "n_val": int(len(val_df))}


def _forecast_iterative(
    history: pd.DataFrame,
    models: Dict[str, lgb.Booster],
    horizon_start: pd.Timestamp,
    horizon_end: pd.Timestamp,
    target_col: str,
) -> pd.DataFrame:
    """
    逐小时滚动预测：未来时点的 lag/rolling 使用“历史真实 + 已预测”拼接序列计算。
    """
    hist = history.sort_values("datetime").copy()
    hist = hist[["datetime", target_col, "year", "month", "day", "weekday", "hour", "day_of_year", "week_of_year", "season", "is_holiday", "is_weekend", "is_workday"]]
    hist["day_type"] = _day_type_row(hist)

    # 构造未来时间轴（按小时，兼容旧 pandas：不使用 inclusive 参数）
    future_times = pd.date_range(horizon_start, horizon_end, freq="H")
    future_times = future_times[future_times < horizon_end]
    fut = pd.DataFrame({"datetime": future_times})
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

    # 拼接序列，用于计算 lag/rolling
    full = pd.concat([hist.assign(_is_future=0), fut.assign(_is_future=1, **{target_col: np.nan})], ignore_index=True)
    full = full.sort_values("datetime").reset_index(drop=True)

    # 迭代填充未来每小时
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

    # 为了性能：用 numpy 数组定位
    idx_future = full.index[full["_is_future"] == 1].to_numpy()

    for i in idx_future:
        # 只在当前位置之前有足够历史时计算特征
        # base_feature_cols 已包含 is_holiday/is_weekend/is_workday，避免重复列名导致 row.get 返回 Series(object)
        window_df = full.loc[:i, ["datetime", target_col] + base_feature_cols + ["day_type"]].copy()
        window_df = _add_lag_rolling_features(window_df, target_col=target_col)

        row = window_df.iloc[-1]
        day_type = row["day_type"]
        model = models.get(day_type)
        if model is None:
            # 理论上不会发生：四类都训练
            raise RuntimeError(f"缺少 day_type={day_type} 的模型")

        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}])
        # 兼容 pandas 在 concat/缺失值下把 int 列变成 object 的情况
        X_row = X_row.apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = float(model.predict(X_row, num_iteration=model.best_iteration)[0])
        full.at[i, target_col] = pred

    out = full[full["_is_future"] == 1].copy()
    out = out.rename(columns={target_col: "load_pred"})
    out["date"] = out["datetime"].dt.date.astype(str)
    return out[["datetime", "date", "hour", "weekday", "is_workday", "is_holiday", "day_type", "load_pred"]]


def main():
    setup_logger()
    logger.info("=" * 60)
    logger.info("长周期负荷预测（小时级）训练 + 预测")
    logger.info("=" * 60)

    cfg_path = project_root / "configs" / "training" / "load_longcycle_hourly.yaml"
    cfg = load_config(cfg_path)

    features_cfg = cfg.get("features", {})
    training_cfg = cfg.get("training", {})
    pred_cfg = cfg.get("prediction", {})
    out_cfg = cfg.get("output", {})
    lgb_cfg = cfg.get("lightgbm", {})

    time_col = training_cfg.get("time_column", "datetime")
    target_col = training_cfg.get("target_column", "load")
    latency_days = float(training_cfg.get("data_latency_days", 5))
    cutoff_hour = int(training_cfg.get("cutoff_hour", 12))
    val_ratio = float(training_cfg.get("val_ratio", 0.2))
    seed = int(training_cfg.get("random_seed", 42))
    hourly_agg = str(training_cfg.get("hourly_agg", "mean"))

    horizon_months = int(pred_cfg.get("horizon_months", 3))
    horizon_months = int(np.clip(horizon_months, 1, 3))

    market_path = project_root / features_cfg.get(
        "market_features_path", "processed/features_engineered/load/market_features.parquet"
    )
    logger.info(f"读取全市场特征: {market_path}")
    df = pd.read_parquet(market_path)
    if df.empty:
        raise ValueError("market_features 为空，请先运行 scripts/feature_engineering/01_build_load_features.py")

    # 截断到 D-5 12:00（以“今天”为 D）
    reference_time = pd.Timestamp.today()
    df = apply_latency_cutoff_by_reference(
        df=df,
        time_col=time_col,
        reference_time=reference_time,
        latency_days=latency_days,
        cutoff_hour=cutoff_hour,
        desc="长周期训练数据",
    )

    # 聚合到小时级
    dfh = _to_hourly(df, time_col=time_col, target_col=target_col, agg=hourly_agg)
    dfh = _add_lag_rolling_features(dfh, target_col=target_col)
    dfh["day_type"] = _day_type_row(dfh)

    # 训练特征列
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

    # 去掉早期缺失较多的行（至少要有 7d 的历史，否则 lag/roll 无意义）
    min_history = 7 * 24
    dfh = dfh.sort_values("datetime").iloc[min_history:].copy()
    dfh = dfh.dropna(subset=[target_col])

    # 分日型训练 4 个模型
    models: Dict[str, lgb.Booster] = {}
    metrics_rows = []
    for day_type in [DAYTYPE_WORKDAY, DAYTYPE_SAT, DAYTYPE_SUN, DAYTYPE_HOLIDAY]:
        sub = dfh[dfh["day_type"] == day_type].copy()
        if len(sub) < 24 * 30:
            logger.warning(f"日型 {day_type} 样本过少: {len(sub)}，仍尝试训练（效果可能不稳定）")
        logger.info(f"训练日型模型: {day_type}，样本数={len(sub)}")
        model, m = _train_one_model(
            df=sub,
            feature_cols=feature_cols,
            target_col=target_col,
            val_ratio=val_ratio,
            lgb_cfg=lgb_cfg,
            seed=seed,
        )
        models[day_type] = model
        metrics_rows.append({"day_type": day_type, **m})

    models_dir = project_root / out_cfg.get("models_dir", "models/load_models/longcycle_hourly")
    models_dir.mkdir(parents=True, exist_ok=True)
    for day_type, model in models.items():
        p = models_dir / f"longcycle_hourly_{day_type}_lgbm.txt"
        model.save_model(str(p))
        logger.info(f"已保存模型: {p}")

    metrics_dir = project_root / out_cfg.get("metrics_dir", "outputs/metrics/load_longcycle_hourly")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "val_metrics_by_day_type.csv"
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False, encoding="utf-8-sig")
    logger.info(f"验证指标已保存: {metrics_path}")

    # 预测未来 1-3 个月（小时级）
    last_hist_time = pd.to_datetime(dfh["datetime"]).max()
    horizon_start = (pd.Timestamp.today().normalize())  # 从 D 当天 00:00 开始输出
    horizon_end = horizon_start + pd.DateOffset(months=horizon_months)
    logger.info(f"开始滚动预测：[{horizon_start} , {horizon_end})，小时粒度")

    preds = _forecast_iterative(
        history=dfh[dfh["datetime"] <= last_hist_time].copy(),
        models=models,
        horizon_start=horizon_start,
        horizon_end=horizon_end,
        target_col=target_col,
    )

    out_pred_dir = project_root / out_cfg.get("predictions_dir", "outputs/predictions/load_longcycle_hourly")
    out_pred_dir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.today().strftime("%Y%m%d")
    out_path = out_pred_dir / f"load_longcycle_hourly_pred_{stamp}_M{horizon_months}.csv"
    preds.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info(f"预测结果已保存: {out_path}，行数={len(preds)}")

    logger.info("=" * 60)
    logger.info("长周期训练+预测完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

