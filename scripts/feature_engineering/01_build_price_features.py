#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
电价特征工程主脚本
读取清洗后的日粒度电价，构造特征与三类预测表并保存。
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from loguru import logger

from src.features.price_feature_engineer import PriceFeatureEngineer
from src.utils.config import load_config
from src.utils.logger import setup_logger

setup_logger()


def main():
    logger.info("=" * 60)
    logger.info("电价特征工程开始")
    logger.info("=" * 60)

    config_path = project_root / "configs" / "features" / "price_features_config.yaml"
    config = load_config(config_path)
    data_dir = Path(config.get("data_dir", "processed/price_data"))
    out_dir = Path(config.get("features_output_dir", "processed/features_engineered/price"))
    out_dir.mkdir(parents=True, exist_ok=True)

    daily_path = data_dir / "price_daily.parquet"
    if not daily_path.exists():
        raise FileNotFoundError(f"请先运行 01_process_price_data.py 生成 {daily_path}")

    daily = pd.read_parquet(daily_path)
    logger.info(f"日粒度数据: {daily.shape}")

    engineer = PriceFeatureEngineer(config)
    # 合并广州市天河区小时气温（日聚合为 气温_mean/min/max）；is_holiday、is_weekend 在 build_time_features 中由 date 计算
    daily = engineer.load_and_merge_temperature_daily(daily, project_root)
    logger.info(f"合并气温与节假日/周末后: {daily.shape}")

    features = engineer.build_all_daily_features(daily)
    # 去掉全 NaN 列
    features = features.dropna(axis=1, how="all")
    targets_d14 = engineer.build_d14_targets(daily)
    targets_monthly = engineer.build_monthly_avg_target(daily)

    pred_d14, pred_monthly, pred_da_vs_rt = engineer.merge_features_and_targets(
        features, targets_d14, targets_monthly
    )

    # 剔除目标全 NaN 的行
    y_cols_d14 = [c for c in pred_d14.columns if c.startswith("y_日前_D")]
    if y_cols_d14:
        pred_d14 = pred_d14.dropna(subset=y_cols_d14)
    pred_d14.to_parquet(out_dir / "prediction_table_d14.parquet", index=False)
    logger.info(f"D+1~D+4 预测表: {pred_d14.shape} -> {out_dir / 'prediction_table_d14.parquet'}")

    if not pred_monthly.empty:
        pred_monthly = pred_monthly.dropna(subset=["y_下月日均日前"])
        pred_monthly.to_parquet(out_dir / "prediction_table_monthly.parquet", index=False)
        logger.info(f"下月平均预测表: {pred_monthly.shape} -> {out_dir / 'prediction_table_monthly.parquet'}")

    if not pred_da_vs_rt.empty:
        da_rt_cols = [c for c in pred_da_vs_rt.columns if c.startswith("y_日前高于实时")]
        pred_da_vs_rt = pred_da_vs_rt.dropna(subset=da_rt_cols)
        pred_da_vs_rt.to_parquet(out_dir / "prediction_table_da_vs_rt.parquet", index=False)
        logger.info(f"日前vs实时预测表: {pred_da_vs_rt.shape} -> {out_dir / 'prediction_table_da_vs_rt.parquet'}")

    features.to_parquet(out_dir / "price_features.parquet", index=False)
    logger.info(f"特征表: {out_dir / 'price_features.parquet'}")

    logger.info("=" * 60)
    logger.info("电价特征工程完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
