#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
独立市场负荷预测模型训练脚本 - LightGBM

仅使用全市场特征数据训练 LightGBM 回归模型（方法二：独立模型）。
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Tuple, List
import lightgbm as lgb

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


def load_market_data(config: dict) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """加载市场特征数据，返回特征矩阵和标签。"""
    features_cfg = config.get("features", {})
    training_cfg = config.get("training", {})

    market_path = Path(features_cfg.get("market_features_path", "processed/features_engineered/load/market_features.parquet"))

    logger.info(f"加载全市场特征: {market_path}")
    market_df = pd.read_parquet(market_path)

    # 只保留数值公共特征
    feature_cols = NUMERIC_COMMON_FEATURES.copy()
    target_col = training_cfg.get("target_column", "load")
    time_col = training_cfg.get("time_column", "datetime")

    # 过滤存在的列
    feature_cols = [c for c in feature_cols if c in market_df.columns]

    # 确保时间列为datetime类型
    market_df[time_col] = pd.to_datetime(market_df[time_col])

    # D-n 数据滞后过滤
    latency_days = training_cfg.get("data_latency_days", 0)
    market_df = apply_latency_cutoff(market_df, time_col, latency_days, desc="市场特征数据")

    # 按时间排序
    market_df = market_df.sort_values(time_col)

    X = market_df[feature_cols]
    y = market_df[target_col]

    logger.info(f"市场训练数据形状: X={X.shape}, y={y.shape}")
    logger.info(f"负荷范围: [{y.min():.2f}, {y.max():.2f}]")
    return X, y, feature_cols


def train_val_test_split_time_based(
    X: pd.DataFrame,
    y: pd.Series,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
):
    """按时间顺序划分训练集 / 验证集 / 测试集（train_ratio + val_ratio + test_ratio = 1）。"""
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val
    if n_test <= 0:
        n_test = 0
        n_val = n - n_train

    X_train = X.iloc[:n_train]
    y_train = y.iloc[:n_train]
    X_val = X.iloc[n_train : n_train + n_val]
    y_val = y.iloc[n_train : n_train + n_val]
    X_test = X.iloc[n_train + n_val :]
    y_test = y.iloc[n_train + n_val :]

    logger.info(
        f"训练集: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算回归评估指标。"""
    mae = mean_absolute_error(y_true, y_pred)
    # 兼容旧版本 sklearn：不支持 squared 参数时手动开方
    try:
        rmse = mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None))) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def main():
    """主函数：训练独立市场 LightGBM 模型。"""
    setup_logger()
    logger.info("=" * 60)
    logger.info("独立市场负荷预测模型训练 - LightGBM")
    logger.info("=" * 60)

    # 加载配置
    config_path = project_root / "configs" / "training" / "load_independent_model.yaml"
    if not config_path.exists():
        # 如果独立模型配置文件不存在，使用统一模型配置
        config_path = project_root / "configs" / "training" / "load_unified_model.yaml"
        logger.warning(f"未找到独立模型配置文件，使用统一模型配置: {config_path}")
    
    config = load_config(config_path)

    # 数据准备
    X, y, feature_cols = load_market_data(config)
    training_cfg = config.get("training", {})
    train_ratio = float(training_cfg.get("train_ratio", 0.6))
    val_ratio = float(training_cfg.get("val_ratio", 0.2))
    test_ratio = float(training_cfg.get("test_ratio", 0.2))

    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split_time_based(
        X, y, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio
    )

    # 是否对目标做归一化（仅市场数据）
    normalize_target = bool(training_cfg.get("normalize_target", False))
    market_scale = float(training_cfg.get("market_target_scale", 100000.0))

    if normalize_target:
        logger.info(f"对目标做归一化: 市场缩放={market_scale}")
        y_train_used = y_train.values / market_scale
        y_val_used = y_val.values / market_scale
    else:
        logger.info("不对目标做归一化，直接使用原始负荷值")
        y_train_used = y_train.values
        y_val_used = y_val.values

    # LightGBM 参数
    lgb_cfg = config.get("lightgbm", {})
    params = {
        "learning_rate": lgb_cfg.get("learning_rate", 0.02),
        "num_leaves": lgb_cfg.get("num_leaves", 127),
        "objective": lgb_cfg.get("objective", "regression"),
        "metric": lgb_cfg.get("metric", "rmse"),
        "feature_fraction": lgb_cfg.get("feature_fraction", 0.8),
        "bagging_fraction": lgb_cfg.get("bagging_fraction", 0.9),
        "bagging_freq": lgb_cfg.get("bagging_freq", 4),
        "max_depth": lgb_cfg.get("max_depth", -1),
        "verbose": -1,
    }
    num_boost_round = int(lgb_cfg.get("n_estimators", 2000))
    early_stopping_rounds = int(lgb_cfg.get("early_stopping_rounds", 100))

    logger.info(f"LightGBM 参数: {params}")

    lgb_train = lgb.Dataset(X_train, label=y_train_used)
    lgb_val = lgb.Dataset(X_val, label=y_val_used)

    # 使用 callback 方式做早停，兼容不同版本的 lightgbm
    callbacks = []
    if early_stopping_rounds and early_stopping_rounds > 0:
        callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=True))
    callbacks.append(lgb.log_evaluation(period=100))

    model = lgb.train(
        params,
        lgb_train,
        num_boost_round=num_boost_round,
        valid_sets=[lgb_train, lgb_val],
        valid_names=["train", "valid"],
        callbacks=callbacks,
    )

    # 验证集评估（仅用于监控，不用于选模型）
    y_val_pred_scaled = model.predict(X_val, num_iteration=model.best_iteration)
    y_val_pred = y_val_pred_scaled * market_scale if normalize_target else y_val_pred_scaled
    val_metrics = evaluate_regression(y_val.values, y_val_pred)
    logger.info(f"验证集评估指标: {val_metrics}")

    # 测试集评估（最终表现，训练过程中未使用）
    y_test_pred_scaled = model.predict(X_test, num_iteration=model.best_iteration)
    y_test_pred = y_test_pred_scaled * market_scale if normalize_target else y_test_pred_scaled
    test_metrics = evaluate_regression(y_test.values, y_test_pred)
    logger.info(f"测试集评估指标: {test_metrics}")

    # 保存模型与评估结果
    models_dir = project_root / "models" / "load_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "market_only_load_lgbm.txt"
    model.save_model(str(model_path))
    logger.info(f"模型已保存: {model_path}")

    output_dir = project_root / "outputs" / "metrics" / "load"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([val_metrics]).to_csv(
        output_dir / "market_only_lgbm_metrics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([test_metrics]).to_csv(
        output_dir / "market_only_lgbm_test_metrics.csv", index=False, encoding="utf-8-sig"
    )
    logger.info(f"验证集指标已保存: market_only_lgbm_metrics.csv")
    logger.info(f"测试集指标已保存: market_only_lgbm_test_metrics.csv")

    # 保存特征重要性
    importance_df = pd.DataFrame(
        {"feature": feature_cols, "importance": model.feature_importance(importance_type="gain")}
    ).sort_values("importance", ascending=False)
    importance_path = output_dir / "market_only_lgbm_feature_importance.csv"
    importance_df.to_csv(importance_path, index=False, encoding="utf-8-sig")
    logger.info(f"特征重要性已保存: {importance_path}")

    logger.info("=" * 60)
    logger.info("LightGBM 独立市场模型训练完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
