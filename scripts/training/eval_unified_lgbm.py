#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统一 LightGBM 负荷模型评估脚本

功能：
- 使用与训练阶段相同的特征处理和时间切分方式，加载已训练的统一 LightGBM 模型；
- 计算整体及分组（统调 vs 企业）的 MAE / RMSE / MAPE；
- 计算简单基线（D-5 约束下使用 lag_5d，即前 5 日同一时段负荷）作为对比；
- 将评估结果保存到 outputs/metrics/load/ 目录，用于方法总结。
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb

from src.utils.config import load_config
from src.utils.logger import setup_logger


# 与训练脚本中保持一致的公共数值特征
# D-5 约束：lag/rolling 已按 data_latency_days 调整为 lag_5d, lag_6d, lag_7d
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


def load_and_prepare_data(config):
    """加载并合并市场与企业特征数据，返回特征矩阵和标签，与训练脚本逻辑保持一致。"""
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

    # 按配置对企业数据下采样（与训练保持一致）
    sample_ratio = float(training_cfg.get("company_sample_ratio", 1.0))
    if 0 < sample_ratio < 1.0:
        logger.info(f"对企业数据进行下采样，比例: {sample_ratio}")
        company_df = company_df.sample(
            frac=sample_ratio, random_state=int(training_cfg.get("random_seed", 42))
        )

    # 只保留数值公共特征 + is_market
    feature_cols = NUMERIC_COMMON_FEATURES + ["is_market"]
    target_col = training_cfg.get("target_column", "load")

    feature_cols = [
        c for c in feature_cols if c in market_df.columns and c in company_df.columns or c == "is_market"
    ]

    market_used = market_df[feature_cols + [target_col, training_cfg.get("time_column", "datetime")]]
    company_used = company_df[feature_cols + [target_col, training_cfg.get("time_column", "datetime")]]

    # 合并
    df_all = pd.concat([market_used, company_used], ignore_index=True)
    time_col = training_cfg.get("time_column", "datetime")
    df_all[time_col] = pd.to_datetime(df_all[time_col])

    # 按需下采样总数据量，避免内存溢出
    max_samples = int(training_cfg.get("max_samples", 0) or 0)
    if max_samples > 0 and len(df_all) > max_samples:
        logger.info(f"总样本数 {len(df_all)} 超过 max_samples={max_samples}，随机下采样...")
        df_all = df_all.sample(
            n=max_samples, random_state=int(training_cfg.get("random_seed", 42))
        )

    # 按时间排序（不重置索引，以保持与训练逻辑一致）
    df_all = df_all.sort_values(time_col)

    X = df_all[feature_cols]
    y = df_all[target_col]

    logger.info(f"统一训练/评估数据形状: X={X.shape}, y={y.shape}")
    return X, y, feature_cols


def train_val_split_time_based(X, y, val_ratio: float = 0.2):
    """按时间顺序划分训练集 / 验证集，与训练脚本保持一致。"""
    n_samples = len(X)
    n_train = int(n_samples * (1 - val_ratio))
    X_train, X_val = X.iloc[:n_train], X.iloc[n_train:]
    y_train, y_val = y.iloc[:n_train], y.iloc[n_train:]

    logger.info(f"训练集大小: {len(X_train)}, 验证集大小: {len(X_val)}")
    return X_train, X_val, y_train, y_val


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算回归评估指标（与训练脚本保持一致）。"""
    mae = mean_absolute_error(y_true, y_pred)
    # 兼容旧版本 sklearn：不支持 squared 参数
    try:
        rmse = mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = float(
        np.mean(
            np.abs(y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None)
        )
        * 100.0
    )
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def main():
    setup_logger()
    logger.info("=" * 60)
    logger.info("统一 LightGBM 模型评估开始")
    logger.info("=" * 60)

    # 加载配置
    config_path = project_root / "configs" / "training" / "load_unified_model.yaml"
    config = load_config(config_path)
    training_cfg = config.get("training", {})

    # 加载数据并切分
    X, y, feature_cols = load_and_prepare_data(config)
    val_ratio = float(training_cfg.get("val_ratio", 0.2))
    X_train, X_val, y_train, y_val = train_val_split_time_based(X, y, val_ratio=val_ratio)

    # 目标归一化配置
    normalize_target = bool(training_cfg.get("normalize_target", False))
    market_scale = float(training_cfg.get("market_target_scale", 100000.0))
    company_scale = float(training_cfg.get("company_target_scale", 10.0))

    if normalize_target:
        logger.info(
            f"评估时启用目标归一化: 市场缩放={market_scale}, 企业缩放={company_scale}"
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
        logger.info("评估时不使用目标归一化")
        y_train_used = y_train.values
        y_val_used = y_val.values
        scales_val = np.ones_like(y_val_used)

    # 加载已训练模型
    model_path = project_root / "models" / "load_models" / "unified_load_lgbm.txt"
    logger.info(f"加载模型: {model_path}")
    model = lgb.Booster(model_file=str(model_path))

    # 对验证集做预测（先是缩放空间，再反归一化）
    y_pred_scaled = model.predict(X_val)
    if normalize_target:
        y_pred = y_pred_scaled * scales_val
    else:
        y_pred = y_pred_scaled

    # 整体指标
    overall_metrics = evaluate_regression(y_val.values, y_pred)
    logger.info(f"整体验证指标: {overall_metrics}")

    # 分组指标：统调 vs 企业
    is_market = X_val["is_market"].values == 1
    metrics_market = evaluate_regression(y_val.values[is_market], y_pred[is_market])
    metrics_company = evaluate_regression(y_val.values[~is_market], y_pred[~is_market])

    logger.info(f"统调样本数: {is_market.sum()}, 企业样本数: {(~is_market).sum()}")
    logger.info(f"统调验证指标: {metrics_market}")
    logger.info(f"企业验证指标: {metrics_company}")

    # 简单基线：D-5 约束下使用 lag_5d 作为预测（仅对有 lag_5d 的样本）
    baseline_col = "lag_5d" if "lag_5d" in X_val.columns else "lag_1d"
    if baseline_col in X_val.columns:
        valid_lag = ~X_val[baseline_col].isna().values
        y_true_base = y_val.values[valid_lag]
        y_pred_base = X_val.loc[valid_lag, baseline_col].values

        baseline_overall = evaluate_regression(y_true_base, y_pred_base)
        logger.info(f"基线（{baseline_col}）整体指标: {baseline_overall}")

        base_market = valid_lag & is_market
        base_company = valid_lag & (~is_market)
        if base_market.any():
            baseline_market = evaluate_regression(
                y_val.values[base_market], y_pred_base[base_market[valid_lag]]
            )
        else:
            baseline_market = {}
        if base_company.any():
            baseline_company = evaluate_regression(
                y_val.values[base_company], y_pred_base[base_company[valid_lag]]
            )
        else:
            baseline_company = {}
    else:
        logger.warning(f"X_val 中不存在 {baseline_col} 或 lag_1d 列，无法计算基线指标")
        baseline_overall = {}
        baseline_market = {}
        baseline_company = {}

    # 保存结果
    output_dir = project_root / "outputs" / "metrics" / "load"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 整体 + 分组指标
    eval_rows = []
    eval_rows.append({"group": "overall", **overall_metrics})
    eval_rows.append({"group": "market_only", **metrics_market})
    eval_rows.append({"group": "company_only", **metrics_company})

    eval_df = pd.DataFrame(eval_rows)
    eval_path = output_dir / "unified_lgbm_eval_by_group.csv"
    eval_df.to_csv(eval_path, index=False, encoding="utf-8-sig")
    logger.info(f"分组评估结果已保存: {eval_path}")

    # 基线指标
    baseline_rows = []
    if baseline_overall:
        baseline_rows.append({"group": "overall", **baseline_overall})
    if baseline_market:
        baseline_rows.append({"group": "market_only", **baseline_market})
    if baseline_company:
        baseline_rows.append({"group": "company_only", **baseline_company})

    if baseline_rows:
        baseline_df = pd.DataFrame(baseline_rows)
        baseline_path = output_dir / f"unified_lgbm_baseline_{baseline_col}_metrics.csv"
        baseline_df.to_csv(baseline_path, index=False, encoding="utf-8-sig")
        logger.info(f"基线（{baseline_col}）评估结果已保存: {baseline_path}")

    logger.info("=" * 60)
    logger.info("统一 LightGBM 模型评估完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

