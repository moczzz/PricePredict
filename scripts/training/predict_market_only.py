#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用 market-only 模型对示例数据进行负荷预测。

从 market_features.parquet 取一段数据（默认最近 5 天×96 点），
用已保存的 market_only_load_lgbm 或 market_only_load_xgboost 模型预测，
并输出带真实值、预测值的 CSV。

用法:
  python scripts/training/predict_market_only.py
  python scripts/training/predict_market_only.py --model xgboost --n 288 --out outputs/load/market_only_example_pred.csv
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import argparse
from typing import List

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.config import load_config
from src.utils.logger import setup_logger


def get_feature_cols_from_model(model, backend: str) -> List[str]:
    """从已加载的模型中取特征列名（与训练时一致）。"""
    if backend == "lgbm":
        return list(model.feature_name())
    if backend == "xgboost":
        return list(model.feature_names_in_)
    raise ValueError("backend 应为 lgbm 或 xgboost")


def main():
    setup_logger()

    parser = argparse.ArgumentParser(description="使用 market-only 模型跑示例预测")
    parser.add_argument(
        "--config",
        default="configs/training/load_independent_model.yaml",
        help="训练配置（含 market_target_scale、normalize_target）",
    )
    parser.add_argument(
        "--data",
        default="processed/features_engineered/load/market_features.parquet",
        help="市场特征 parquet",
    )
    parser.add_argument(
        "--model",
        choices=["lgbm", "xgboost"],
        default="lgbm",
        help="使用哪个已保存模型",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=480,
        help="取最近 n 条记录作为示例（默认 480 = 5 天×96 点）",
    )
    parser.add_argument(
        "--out",
        default="outputs/load/market_only_example_predictions.csv",
        help="输出 CSV 路径（含 datetime/date/time_point, load, load_pred）",
    )
    args = parser.parse_args()

    cfg = load_config(project_root / args.config)
    training_cfg = cfg.get("training", {})
    normalize_target = bool(training_cfg.get("normalize_target", True))
    market_scale = float(training_cfg.get("market_target_scale", 100000.0))

    data_path = project_root / args.data
    logger.info(f"读取示例数据: {data_path}，取最近 {args.n} 条")
    df = pd.read_parquet(data_path)
    df = df.sort_values("datetime" if "datetime" in df.columns else "date")
    df = df.tail(int(args.n)).copy()
    logger.info(f"示例数据形状: {df.shape}")

    # 加载模型
    models_dir = project_root / "models" / "load_models"
    if args.model == "lgbm":
        import lightgbm as lgb
        model_path = models_dir / "market_only_load_lgbm.txt"
        model = lgb.Booster(model_file=str(model_path))
    else:
        from xgboost import XGBRegressor
        model_path = models_dir / "market_only_load_xgboost.json"
        model = XGBRegressor()
        model.load_model(str(model_path))

    feature_cols = get_feature_cols_from_model(model, args.model)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"示例数据缺少特征列: {missing}")
    X = df[feature_cols]

    # 预测（与训练时一致：归一化则反缩放）
    y_pred_scaled = model.predict(X)
    y_pred = y_pred_scaled * market_scale if normalize_target else y_pred_scaled
    y_true = df["load"].astype(float).values

    df_out = df[["date", "time_point", "load"]].copy() if "date" in df.columns else df[["time_point", "load"]].copy()
    if "datetime" in df.columns:
        df_out.insert(0, "datetime", df["datetime"])
    df_out["load_pred"] = y_pred
    df_out = df_out.rename(columns={"load": "load_true"})

    out_path = project_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info(f"预测结果已保存: {out_path}，共 {len(df_out)} 行")

    # 打印简要指标
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    logger.info(f"本段示例 MAE={mae:.2f}, RMSE={rmse:.2f}")
    logger.info(f"负荷真实值范围: [{y_true.min():.2f}, {y_true.max():.2f}]，预测值范围: [{y_pred.min():.2f}, {y_pred.max():.2f}]")


if __name__ == "__main__":
    main()
