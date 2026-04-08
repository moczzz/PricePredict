#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
按聚类簇分别训练企业负荷预测 XGBoost 模型（满足 D-5 数据滞后）。

训练数据使用“企业特征长表”：
  processed/features_engineered/load/company_features.parquet

聚类结果使用：
  processed/features_engineered/load/company_cluster_mapping.parquet

核心约束（D-5）：
  - 使用 src.utils.data_latency.apply_latency_cutoff 对数据按时间做截断：
    仅使用 <= (max_time - 5 天) 的样本参与训练/验证

输出：
  - 模型：models/load_models/company_cluster_{cluster_id}_xgboost.json
  - 指标：outputs/metrics/load/company_cluster_{cluster_id}_xgboost_metrics.csv
  - 特征重要性：outputs/metrics/load/company_cluster_{cluster_id}_xgboost_feature_importance.csv
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.utils.config import load_config
from src.utils.data_latency import apply_latency_cutoff
from src.utils.logger import setup_logger


NUMERIC_FEATURES = [
    # time_point-level
    "time_point",
    # date/time derived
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
    # D-5 constraint lags
    "lag_5d",
    "lag_6d",
    "lag_7d",
    # rolling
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
    # temperature (if available)
    "temperature",
    "temp_rolling_mean_24h",
    "temp_rolling_mean_7d",
    "temp_diff_1h",
    "temp_diff_24h",
]


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    try:
        rmse = mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None))) * 100)
    return {"MAE": float(mae), "RMSE": float(rmse), "MAPE": float(mape)}


def train_val_split_time_based(df: pd.DataFrame, time_col: str, val_ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(time_col)
    n = len(df)
    n_train = int(n * (1 - val_ratio))
    return df.iloc[:n_train], df.iloc[n_train:]


def load_cluster_mapping(mapping_path: Path) -> pd.DataFrame:
    m = pd.read_parquet(mapping_path)
    if "company" not in m.columns or "cluster_id" not in m.columns:
        raise ValueError(f"聚类映射表缺少 company/cluster_id 列: {list(m.columns)}")
    m = m[["company", "cluster_id"]].copy()
    m["company"] = m["company"].astype(str)
    m["cluster_id"] = m["cluster_id"].astype(int)
    return m


def main():
    setup_logger()

    parser = argparse.ArgumentParser(description="按企业聚类簇训练 XGBoost（D-5）")
    parser.add_argument(
        "--config",
        default="configs/training/load_independent_model.yaml",
        help="训练配置 yaml（默认含 data_latency_days=5）",
    )
    parser.add_argument(
        "--company-features",
        default="processed/features_engineered/load/company_features.parquet",
        help="企业特征长表 parquet",
    )
    parser.add_argument(
        "--cluster-mapping",
        default="processed/features_engineered/load/company_cluster_mapping.parquet",
        help="聚类映射表 parquet",
    )
    parser.add_argument(
        "--clusters",
        default="",
        help="仅训练指定簇（逗号分隔），为空则训练全部簇",
    )
    parser.add_argument(
        "--max-samples-per-cluster",
        type=int,
        default=0,
        help="每簇最多样本数（0 表示不限制，样本过大建议设 2_000_000 等）",
    )
    args = parser.parse_args()

    cfg = load_config(project_root / args.config)
    training_cfg: Dict = cfg.get("training", {})
    xgb_cfg: Dict = cfg.get("xgboost", {})

    target_col = training_cfg.get("target_column", "load")
    time_col = training_cfg.get("time_column", "datetime")
    latency_days = training_cfg.get("data_latency_days", 5)
    val_ratio = float(training_cfg.get("val_ratio", 0.2))
    random_seed = int(training_cfg.get("random_seed", 42))

    normalize_target = bool(training_cfg.get("normalize_target", True))
    company_scale = float(training_cfg.get("company_target_scale", 10.0))

    company_path = project_root / args.company_features
    mapping_path = project_root / args.cluster_mapping

    logger.info(f"加载企业特征长表: {company_path}")
    company_df = pd.read_parquet(company_path)
    logger.info(f"企业特征形状: {company_df.shape}")

    mapping = load_cluster_mapping(mapping_path)
    logger.info(f"加载聚类映射: {mapping_path} (companies={len(mapping)})")

    # 合并 cluster_id（按 company）
    company_df["company"] = company_df["company"].astype(str)
    company_df = company_df.merge(mapping, on="company", how="left")
    n_missing = int(company_df["cluster_id"].isna().sum())
    if n_missing > 0:
        logger.warning(f"有 {n_missing} 行缺少 cluster_id，将被丢弃")
        company_df = company_df.dropna(subset=["cluster_id"])
    company_df["cluster_id"] = company_df["cluster_id"].astype(int)

    # D-5 截断
    company_df[time_col] = pd.to_datetime(company_df[time_col])
    company_df = apply_latency_cutoff(company_df, time_col, latency_days, desc="企业聚类训练数据")

    # 选择可用特征列
    feature_cols = [c for c in NUMERIC_FEATURES if c in company_df.columns]
    if not feature_cols:
        raise ValueError("没有找到任何可用特征列，请检查 company_features.parquet")

    # 指定训练簇
    all_clusters = sorted(company_df["cluster_id"].unique().tolist())
    if args.clusters.strip():
        wanted = sorted({int(x) for x in args.clusters.split(",") if x.strip()})
        clusters = [c for c in wanted if c in set(all_clusters)]
    else:
        clusters = all_clusters

    logger.info(f"将训练簇: {clusters}")
    logger.info(f"特征列数: {len(feature_cols)}，示例: {feature_cols[:10]}")

    models_dir = project_root / "models" / "load_models"
    metrics_dir = project_root / "outputs" / "metrics" / "load"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # XGBoost 参数（兼容不同版本）
    early_stopping_rounds = int(xgb_cfg.get("early_stopping_rounds", 100))
    params = {
        "learning_rate": xgb_cfg.get("learning_rate", 0.02),
        "max_depth": xgb_cfg.get("max_depth", 8),
        "subsample": xgb_cfg.get("subsample", 0.9),
        "colsample_bytree": xgb_cfg.get("colsample_bytree", 0.8),
        "n_estimators": int(xgb_cfg.get("n_estimators", 2000)),
        "reg_lambda": xgb_cfg.get("reg_lambda", 1.0),
        "reg_alpha": xgb_cfg.get("reg_alpha", 0.0),
        "objective": xgb_cfg.get("objective", "reg:squarederror"),
        "tree_method": xgb_cfg.get("tree_method", "hist"),
        "random_state": random_seed,
        "eval_metric": xgb_cfg.get("eval_metric", "rmse"),
        "n_jobs": -1,
    }

    for cid in clusters:
        logger.info("=" * 60)
        logger.info(f"训练 cluster_id={cid}")
        logger.info("=" * 60)

        df_c = company_df[company_df["cluster_id"] == cid].copy()
        df_c = df_c.sort_values(time_col)

        max_samples = int(args.max_samples_per_cluster or 0)
        if max_samples > 0 and len(df_c) > max_samples:
            logger.info(f"簇样本数 {len(df_c)} > {max_samples}，随机下采样")
            df_c = df_c.sample(n=max_samples, random_state=random_seed).sort_values(time_col)

        train_df, val_df = train_val_split_time_based(df_c, time_col=time_col, val_ratio=val_ratio)
        logger.info(f"训练集: {len(train_df)}，验证集: {len(val_df)}")

        X_train = train_df[feature_cols]
        y_train = train_df[target_col].astype(float).values
        X_val = val_df[feature_cols]
        y_val = val_df[target_col].astype(float).values

        if normalize_target:
            y_train_used = y_train / company_scale
            y_val_used = y_val / company_scale
        else:
            y_train_used = y_train
            y_val_used = y_val

        # 兼容不同版本 XGBoost 的 early stopping 参数位置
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
                model = XGBRegressor(**params, early_stopping_rounds=early_stopping_rounds)
            except TypeError:
                use_fit_early_stopping = True

        if model is None:
            model = XGBRegressor(**params)

        if use_fit_early_stopping and early_stopping_rounds > 0:
            fit_kwargs["early_stopping_rounds"] = early_stopping_rounds

        try:
            model.fit(**fit_kwargs)
        except TypeError as exc:
            if "early_stopping_rounds" in str(exc):
                fit_kwargs.pop("early_stopping_rounds", None)
                logger.warning("当前 XGBoost 版本不支持 early_stopping_rounds，已跳过早停。")
                model.fit(**fit_kwargs)
            else:
                raise

        y_pred_scaled = model.predict(X_val)
        y_pred = y_pred_scaled * company_scale if normalize_target else y_pred_scaled
        metrics = evaluate_regression(y_val, y_pred)
        metrics.update(
            {
                "cluster_id": int(cid),
                "n_train": int(len(train_df)),
                "n_val": int(len(val_df)),
                "latency_days": float(latency_days),
                "normalize_target": bool(normalize_target),
                "company_target_scale": float(company_scale),
                "best_iteration": int(getattr(model, "best_iteration", 0) or 0),
            }
        )
        logger.info(f"cluster_id={cid} 验证指标: {metrics}")

        # 保存模型
        model_path = models_dir / f"company_cluster_{cid}_xgboost.json"
        model.save_model(str(model_path))
        logger.info(f"模型已保存: {model_path}")

        # 保存指标
        metrics_path = metrics_dir / f"company_cluster_{cid}_xgboost_metrics.csv"
        pd.DataFrame([metrics]).to_csv(metrics_path, index=False, encoding="utf-8-sig")

        # 保存特征重要性
        try:
            importances = model.feature_importances_
            imp_df = pd.DataFrame({"feature": feature_cols, "importance": importances}).sort_values(
                "importance", ascending=False
            )
            imp_path = metrics_dir / f"company_cluster_{cid}_xgboost_feature_importance.csv"
            imp_df.to_csv(imp_path, index=False, encoding="utf-8-sig")
        except Exception as e:
            logger.warning(f"保存特征重要性失败: {e}")

    logger.info("全部簇训练完成。")


if __name__ == "__main__":
    main()

