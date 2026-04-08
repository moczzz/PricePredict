#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
长周期电价预测（小时级，未来 1-3 个月）：
- 每次运行以“预测日 D”为基准，只使用截至 D-5 12:00 的数据重新训练模型
- 按四类日型分别训练 4 个 LightGBM 模型：工作日 / 周六 / 周日 / 节假日
- 输出未来 horizon_months 的逐日逐小时预测结果（日前电价）
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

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
    # 小时序列：用 7/14/28 天同小时滞后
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

    if sample_weight is not None:
        sw = np.asarray(sample_weight).reshape(-1)
        if len(sw) != len(df):
            raise ValueError(f"sample_weight 长度不匹配：{len(sw)} vs {len(df)}")
        w_train = sw[:n_train]
        w_val = sw[n_train:]
    else:
        w_train = None
        w_val = None

    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train)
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
    hist = history.sort_values("datetime").copy()
    hist = hist[["datetime", target_col, "year", "month", "day", "weekday", "hour", "day_of_year", "week_of_year", "season", "is_holiday", "is_weekend", "is_workday"]]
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
        day_type = row["day_type"]
        model = models.get(day_type)
        if model is None:
            raise RuntimeError(f"缺少 day_type={day_type} 的模型")
        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}])
        X_row = X_row.apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = float(model.predict(X_row, num_iteration=model.best_iteration)[0])
        full.at[i, target_col] = pred

    out = full[full["_is_future"] == 1].copy()
    out = out.rename(columns={target_col: "price_da_pred"})
    out["date"] = out["datetime"].dt.date.astype(str)
    return out[["datetime", "date", "hour", "weekday", "is_workday", "is_holiday", "day_type", "price_da_pred"]]


def main():
    setup_logger()
    logger.info("=" * 60)
    logger.info("长周期电价预测（小时级）训练 + 预测")
    logger.info("=" * 60)

    cfg_path = project_root / "configs" / "training" / "price_longcycle_hourly.yaml"
    cfg = load_config(cfg_path)

    data_cfg = cfg.get("data", {})
    training_cfg = cfg.get("training", {})
    pred_cfg = cfg.get("prediction", {})
    out_cfg = cfg.get("output", {})
    lgb_cfg = cfg.get("lightgbm", {})

    time_col = training_cfg.get("time_column", "datetime")
    target_col = training_cfg.get("target_column", "日前电价")
    latency_days = float(training_cfg.get("data_latency_days", 5))
    cutoff_hour = int(training_cfg.get("cutoff_hour", 12))
    val_ratio = float(training_cfg.get("val_ratio", 0.2))
    seed = int(training_cfg.get("random_seed", 42))
    holiday_use_all = bool(training_cfg.get("holiday_model_use_all_samples", True))
    holiday_w = float(training_cfg.get("holiday_sample_weight", 5.0))
    non_holiday_w = float(training_cfg.get("non_holiday_sample_weight", 1.0))

    horizon_months = int(pred_cfg.get("horizon_months", 3))
    horizon_months = int(np.clip(horizon_months, 1, 3))

    price_path = project_root / data_cfg.get("price_hourly_path", "processed/price_data/price_cleaned.parquet")
    logger.info(f"读取小时电价数据: {price_path}")
    df = pd.read_parquet(price_path)
    if df.empty:
        raise ValueError("price_cleaned.parquet 为空，请先运行 scripts/data_processing/01_process_price_data.py")
    if time_col not in df.columns or target_col not in df.columns:
        raise ValueError(f"电价数据缺少列：time_col={time_col} 或 target_col={target_col}")

    reference_time = pd.Timestamp.today()
    df = apply_latency_cutoff_by_reference(
        df=df,
        time_col=time_col,
        reference_time=reference_time,
        latency_days=latency_days,
        cutoff_hour=cutoff_hour,
        desc="长周期电价训练数据",
    )

    df = _ensure_time_features(df, time_col=time_col)
    df["day_type"] = _day_type_row(df)
    df = _add_lag_rolling_features(df, time_col=time_col, target_col=target_col)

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

    # 去掉历史不足行
    df = df.sort_values("datetime").iloc[7 * 24 :].copy()
    df = df.dropna(subset=[target_col])

    models: Dict[str, lgb.Booster] = {}
    metrics_rows = []
    for day_type in [DAYTYPE_WORKDAY, DAYTYPE_SAT, DAYTYPE_SUN, DAYTYPE_HOLIDAY]:
        if day_type == DAYTYPE_HOLIDAY and holiday_use_all:
            # 折中方案：节假日模型用全量训练，但对节假日样本加权
            sub = df.copy()
            sw = np.where(sub["day_type"].values == DAYTYPE_HOLIDAY, holiday_w, non_holiday_w).astype(float)
            logger.info(
                f"训练日型模型: {day_type}（全量加权），样本数={len(sub)}，"
                f"holiday_w={holiday_w}, non_holiday_w={non_holiday_w}"
            )
            model, m = _train_one_model(sub, feature_cols, target_col, val_ratio, lgb_cfg, seed, sample_weight=sw)
            # 额外输出：仅在验证集的“节假日子集”上算一次指标，便于对比
            sub_sorted = sub.sort_values("datetime")
            n = len(sub_sorted)
            n_train = int(n * (1 - val_ratio))
            val_part = sub_sorted.iloc[n_train:].copy()
            val_h = val_part[val_part["day_type"] == DAYTYPE_HOLIDAY].copy()
            if len(val_h) > 0:
                X_h = val_h[feature_cols].fillna(0)
                y_h = val_h[target_col].values
                pred_h = model.predict(X_h, num_iteration=model.best_iteration)
                mae_h = float(np.mean(np.abs(y_h - pred_h)))
                rmse_h = float(np.sqrt(np.mean((y_h - pred_h) ** 2)))
                denom_h = np.clip(np.abs(y_h), 1e-6, None)
                mape_h = float(np.mean(np.abs((y_h - pred_h) / denom_h)) * 100)
                m.update({"val_holiday_MAE": mae_h, "val_holiday_RMSE": rmse_h, "val_holiday_MAPE": mape_h, "val_holiday_n": int(len(val_h))})
        else:
            sub = df[df["day_type"] == day_type].copy()
            logger.info(f"训练日型模型: {day_type}，样本数={len(sub)}")
            model, m = _train_one_model(sub, feature_cols, target_col, val_ratio, lgb_cfg, seed)
        models[day_type] = model
        metrics_rows.append({"day_type": day_type, **m})

    models_dir = project_root / out_cfg.get("models_dir", "models/price_models/longcycle_hourly")
    models_dir.mkdir(parents=True, exist_ok=True)
    for day_type, model in models.items():
        p = models_dir / f"price_longcycle_hourly_{day_type}_lgbm.txt"
        model.save_model(str(p))
        logger.info(f"已保存模型: {p}")

    metrics_dir = project_root / out_cfg.get("metrics_dir", "outputs/metrics/price_longcycle_hourly")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "val_metrics_by_day_type.csv"
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False, encoding="utf-8-sig")
    logger.info(f"验证指标已保存: {metrics_path}")

    horizon_start = pd.Timestamp.today().normalize()
    horizon_end = horizon_start + pd.DateOffset(months=horizon_months)
    logger.info(f"开始滚动预测：[{horizon_start} , {horizon_end})，小时粒度")

    preds = _forecast_iterative(
        history=df.copy(),
        models=models,
        horizon_start=horizon_start,
        horizon_end=horizon_end,
        target_col=target_col,
    )

    out_pred_dir = project_root / out_cfg.get("predictions_dir", "outputs/predictions/price_longcycle_hourly")
    out_pred_dir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.today().strftime("%Y%m%d")
    out_path = out_pred_dir / f"price_longcycle_hourly_pred_{stamp}_M{horizon_months}.csv"
    preds.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info(f"预测结果已保存: {out_path}，行数={len(preds)}")

    logger.info("=" * 60)
    logger.info("长周期电价训练+预测完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

