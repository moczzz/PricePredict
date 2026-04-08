"""
仅日前/实时电价（无能源、无气温）构造 D+1~D+4「日前高于实时」日度预测表。
供方向性训练与推理复用。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
from loguru import logger

from src.data.price_data_processor import PriceDataProcessor
from src.features.price_feature_engineer import PriceFeatureEngineer


def build_features_table_price_only(
    market_long: pd.DataFrame,
    feat_config: Dict[str, Any],
    proc_config: Dict[str, Any],
) -> pd.DataFrame:
    """
    输入：小时长表（含 datetime/date/time_point、日前电价、实时电价）。
    输出：仅特征宽表（含 date + feature cols），不要求 y_* 目标列，适用于推理。
    """
    processor = PriceDataProcessor(proc_config)
    cleaned = processor.clean_data(market_long)
    daily = processor.to_daily_aggregates(cleaned, extra_numeric_columns=[])
    if daily.empty:
        raise ValueError("日聚合结果为空")

    engineer = PriceFeatureEngineer(feat_config)
    features = engineer.build_all_daily_features(daily)
    features = features.dropna(axis=1, how="all")
    if "date" in features.columns:
        features["date"] = pd.to_datetime(features["date"])
    logger.info(f"price_only 特征表: {features.shape}")
    return features


def build_prediction_table_price_only(
    market_long: pd.DataFrame,
    feat_config: Dict[str, Any],
    proc_config: Dict[str, Any],
) -> pd.DataFrame:
    """
    输入：小时长表（含 datetime/date/time_point、日前电价、实时电价）。
    输出：与训练一致的 pred_da_vs_rt 宽表（含 y_日前高于实时_D1~D4）。
    """
    processor = PriceDataProcessor(proc_config)
    cleaned = processor.clean_data(market_long)
    daily = processor.to_daily_aggregates(cleaned, extra_numeric_columns=[])
    if daily.empty:
        raise ValueError("日聚合结果为空")

    rt_ok = any("实时" in c and "mean" in c for c in daily.columns)
    if not rt_ok:
        raise ValueError(
            "日表缺少实时电价日均价列（如 实时_mean），无法构造「日前高于实时」标签；"
            "请确认数据含实时电价且清洗后非全空。"
        )

    engineer = PriceFeatureEngineer(feat_config)
    features = engineer.build_all_daily_features(daily)
    features = features.dropna(axis=1, how="all")
    targets_d14 = engineer.build_d14_targets(daily)
    targets_monthly = pd.DataFrame()
    _, _, pred_da_vs_rt = engineer.merge_features_and_targets(features, targets_d14, targets_monthly)

    da_rt_cols = [c for c in pred_da_vs_rt.columns if c.startswith("y_日前高于实时")]
    if not da_rt_cols:
        raise ValueError("未生成 y_日前高于实时_* 列")

    pred_da_vs_rt = pred_da_vs_rt.dropna(subset=da_rt_cols)
    if pred_da_vs_rt.empty:
        raise ValueError("日前vs实时预测表在 dropna 后为空，请检查实时覆盖与 data_latency_days 设置")

    logger.info(f"price_only 预测表: {pred_da_vs_rt.shape}")
    return pred_da_vs_rt
