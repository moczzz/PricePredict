#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统一负荷预测模型训练脚本 - XGBoost

使用全市场 + 企业的长表特征（market_features + company_features）
训练一个统一的 XGBoost 回归模型。
"""
import sys
from pathlib import Path

from typing import List, Tuple

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from src.utils.config import load_config
from src.utils.data_latency import apply_latency_cutoff
from src.utils.logger import setup_logger


NUMERIC_COMMON_FEATURES = [
    "time_point",
    "year",
    "month",
    "day",
    "weekday",
    "is_weekend",
    "day_of_year",
    "week_of_year",
    "is_holiday",
    "season",
    "hour",
    "minute",
    "peak_valley_flat",
    "is_workday",
    "lag_5d",
    "lag_6d",
    "lag_7d",
    "rolling_mean_7d",
    "rolling_std_7d",
    "rolling_max_7d",
    "rolling_min_7d",
    "rolling_median_7d",
    "rolling_mean_30d",
    "rolling_std_30d",
    "rolling_max_30d",
    "rolling_min_30d",
    "rolling_median_30d",
]


def load_and_prepare_data(config: dict) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """加载并合并市场与企业特征数据，返回特征矩阵和标签。"""
    features_cfg = config.get("features", {})
    training_cfg = config.get("training", {})

    market_path = Path(features_cfg.get("market_features_path", "processed/features_engineered/load/market_features.parquet"))
    company_path = Path(features_cfg.get("company_features_path", "processed/features_engineered/load/company_features.parquet"))

    logger.info(f"加载全市场特征: {market_path}")
    market_df = pd.read_parquet(market_path)

    logger.info(f"加载企业特征: {company_path}")
    company_df = pd.read_parquet(company_path)

    # 标记来源：1=市场，0=企业
    market_df = market_df.copy()
    company_df = company_df.copy()
    market_df["is_market"] = 1
    company_df["is_market"] = 0

    # 按配置下采样企业数据（可选）
    sample_ratio = float(training_cfg.get("company_sample_ratio", 1.0))
    if 0 < sample_ratio < 1.0:
        logger.info(f"对企业数据进行下采样，比例: {sample_ratio}")
        company_df = company_df.sample(frac=sample_ratio, random_state=int(training_cfg.get("random_seed", 42)))

    # 只保留数值公共特征 + is_market
    feature_cols = NUMERIC_COMMON_FEATURES + ["is_market"]
    target_col = training_cfg.get("target_column", "load")

    # 过滤存在的列
    feature_cols = [c for c in feature_cols if c in market_df.columns and c in company_df.columns or c == "is_market"]

    market_used = market_df[feature_cols + [target_col, training_cfg.get("time_column", "datetime")]]
    company_used = company_df[feature_cols + [target_col, training_cfg.get("time_column", "datetime")]]

    # 合并
    df_all = pd.concat([market_used, company_used], ignore_index=True)
    time_col = training_cfg.get("time_column", "datetime")
    df_all[time_col] = pd.to_datetime(df_all[time_col])

    # D-n 数据滞后过滤（默认 D-0 不过滤）
    latency_days = training_cfg.get("data_latency_days", 0)
    df_all = apply_latency_cutoff(df_all, time_col, latency_days, desc="统一训练数据")

    # 按需下采样总数据量，避免内存溢出
    max_samples = int(training_cfg.get("max_samples", 0) or 0)
    if max_samples > 0 and len(df_all) > max_samples:
        logger.info(f"总样本数 {len(df_all)} 超过 max_samples={max_samples}，随机下采样...")
        df_all = df_all.sample(n=max_samples, random_state=int(training_cfg.get("random_seed", 42)))

    # 按时间排序（不再 reset_index，避免额外复制）
    df_all = df_all.sort_values(time_col)

    X = df_all[feature_cols]
    y = df_all[target_col]

    logger.info(f"统一训练数据形状: X={X.shape}, y={y.shape}")
    return X, y, feature_cols


def train_val_split_time_based(X: pd.DataFrame, y: pd.Series, val_ratio: float = 0.2):
    """按时间顺序划分训练集 / 验证集。"""
    n_samples = len(X)
    n_train = int(n_samples * (1 - val_ratio))
    X_train, X_val = X.iloc[:n_train], X.iloc[n_train:]
    y_train, y_val = y.iloc[:n_train], y.iloc[n_train:]

    logger.info(f"训练集大小: {len(X_train)}, 验证集大小: {len(X_val)}")
    return X_train, X_val, y_train, y_val


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算回归评估指标。"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None))))
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def main():
    """主函数：训练统一 XGBoost 模型。"""
    setup_logger()
    logger.info("=" * 60)
    logger.info("统一负荷预测模型训练 - XGBoost")
    logger.info("=" * 60)

    # 加载配置
    config_path = project_root / "configs" / "training" / "load_unified_model.yaml"
    config = load_config(config_path)

    # 数据准备
    X, y, feature_cols = load_and_prepare_data(config)
    training_cfg = config.get("training", {})
    val_ratio = float(training_cfg.get("val_ratio", 0.2))

    X_train, X_val, y_train, y_val = train_val_split_time_based(X, y, val_ratio=val_ratio)

    # 是否对目标做归一化（市场与企业使用不同缩放系数）
    normalize_target = bool(training_cfg.get("normalize_target", False))
    market_scale = float(training_cfg.get("market_target_scale", 100000.0))
    company_scale = float(training_cfg.get("company_target_scale", 10.0))

    if normalize_target:
        logger.info(
            f"对目标做归一化: 市场缩放={market_scale}, 企业缩放={company_scale} "
            f"(根据 is_market 字段区分)"
        )
        scales_train = np.where(
            X_train["is_market"].values == 1, market_scale, company_scale
        )
        scales_val = np.where(
            X_val["is_market"].values == 1, market_scale, company_scale
        )
        y_train_used = y_train.values / scales_train
        y_val_used = y_val.values / scales_val
    else:
        logger.info("不对目标做归一化，直接使用原始负荷值")
        y_train_used = y_train.values
        y_val_used = y_val.values

    # XGBoost 参数
    xgb_cfg = config.get("xgboost", {})
    params = {
        "learning_rate": xgb_cfg.get("learning_rate", 0.02),
        "max_depth": xgb_cfg.get("max_depth", 8),
        "subsample": xgb_cfg.get("subsample", 0.9),
        "colsample_bytree": xgb_cfg.get("colsample_bytree", 0.8),
        "n_estimators": xgb_cfg.get("n_estimators", 2000),
        "reg_lambda": xgb_cfg.get("reg_lambda", 1.0),
        "reg_alpha": xgb_cfg.get("reg_alpha", 0.0),
        "objective": xgb_cfg.get("objective", "reg:squarederror"),
        "tree_method": xgb_cfg.get("tree_method", "hist"),
        "random_state": int(training_cfg.get("random_seed", 42)),
        "eval_metric": xgb_cfg.get("eval_metric", "rmse"),
    }

    logger.info(f"XGBoost 参数: {params}")

    early_stopping_rounds = int(xgb_cfg.get("early_stopping_rounds", 100))
    fit_kwargs = {
        "X": X_train,
        "y": y_train_used,
        "eval_set": [(X_train, y_train_used), (X_val, y_val_used)],
        "verbose": 100,
    }

    model = None
    use_fit_early_stopping = False
    if early_stopping_rounds > 0:
        try:
            model = XGBRegressor(
                **params,
                n_jobs=-1,
                early_stopping_rounds=early_stopping_rounds,
            )
        except TypeError:
            use_fit_early_stopping = True

    if model is None:
        model = XGBRegressor(
            **params,
            n_jobs=-1,
        )

    if use_fit_early_stopping and early_stopping_rounds > 0:
        fit_kwargs["early_stopping_rounds"] = early_stopping_rounds

    try:
        model.fit(**fit_kwargs)
    except TypeError as exc:
        if "early_stopping_rounds" in str(exc):
            fit_kwargs.pop("early_stopping_rounds", None)
            logger.warning("当前 XGBoost 版本不支持在 fit 中传入 early_stopping_rounds，已跳过早停操作。")
            model.fit(**fit_kwargs)
        else:
            raise

    # 评估
    y_pred_scaled = model.predict(X_val)

    # 将预测值反归一化回原始负荷量纲
    if normalize_target:
        y_pred = y_pred_scaled * scales_val
    else:
        y_pred = y_pred_scaled

    metrics = evaluate_regression(y_val.values, y_pred)
    logger.info(f"验证集评估指标: {metrics}")

    # 保存模型与评估结果
    models_dir = project_root / "models" / "load_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "unified_load_xgboost.json"
    model.save_model(str(model_path))
    logger.info(f"模型已保存: {model_path}")

    output_dir = project_root / "outputs" / "metrics" / "load"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "unified_xgboost_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False, encoding="utf-8-sig")
    logger.info(f"评估指标已保存: {metrics_path}")

    # 保存特征重要性
    importance = model.feature_importances_
    importance_df = pd.DataFrame(
        {"feature": feature_cols, "importance": importance}
    ).sort_values("importance", ascending=False)
    importance_path = output_dir / "unified_xgboost_feature_importance.csv"
    importance_df.to_csv(importance_path, index=False, encoding="utf-8-sig")
    logger.info(f"特征重要性已保存: {importance_path}")

    logger.info("=" * 60)
    logger.info("XGBoost 统一模型训练完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

