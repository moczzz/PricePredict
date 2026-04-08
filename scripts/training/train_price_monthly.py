#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练下月平均日前电价预测模型（LightGBM + XGBoost）
数据截至本月15日，预测下个月日均日前电价。
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "scripts" / "training"))

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from loguru import logger

from src.utils.config import load_config
from src.utils.logger import setup_logger
from price_train_common import (
    load_price_prediction_table,
    get_feature_and_target_columns,
    time_based_split,
    regression_metrics,
)

setup_logger()


def train_lgb(X_train, y_train, X_val, y_val, params: dict, early_stopping: int):
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    model = lgb.train(
        params,
        train_data,
        num_boost_round=params.get("n_estimators", 1000),
        valid_sets=[train_data, val_data],
        valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False), lgb.log_evaluation(period=0)],
    )
    return model


def train_xgb(X_train, y_train, X_val, y_val, params: dict, early_stopping: int):
    model = xgb.XGBRegressor(
        objective=params.get("objective", "reg:squarederror"),
        eval_metric=params.get("eval_metric", "mape"),
        learning_rate=params.get("learning_rate", 0.05),
        max_depth=params.get("max_depth", 6),
        n_estimators=params.get("n_estimators", 1000),
    )
    fit_params = {"eval_set": [(X_train, y_train), (X_val, y_val)], "verbose": False}
    try:
        model.fit(X_train, y_train, early_stopping_rounds=early_stopping, **fit_params)
    except TypeError:
        try:
            cb = [xgb.callback.EarlyStopping(rounds=early_stopping, save_best=True)]
            model.fit(X_train, y_train, callbacks=cb, **fit_params)
        except (TypeError, AttributeError):
            model.fit(X_train, y_train, **fit_params)
    return model


def main():
    logger.info("=" * 60)
    logger.info("下月平均日前电价预测模型训练（LightGBM + XGBoost）")
    logger.info("=" * 60)

    config_path = project_root / "configs" / "training" / "price_model_config.yaml"
    config = load_config(config_path)
    split_cfg = config.get("split", {})
    train_ratio = float(split_cfg.get("train_ratio", 0.6))
    val_ratio = float(split_cfg.get("val_ratio", 0.2))
    test_ratio = float(split_cfg.get("test_ratio", 0.2))
    out_models = Path(config.get("output", {}).get("models_dir", "models/price_models"))
    out_metrics = Path(config.get("output", {}).get("metrics_dir", "outputs/metrics/price"))
    out_models.mkdir(parents=True, exist_ok=True)
    out_metrics.mkdir(parents=True, exist_ok=True)

    df = load_price_prediction_table(project_root, "prediction_table_monthly", config)
    if df.empty or "y_下月日均日前" not in df.columns:
        logger.warning("下月平均预测表为空或缺少 y_下月日均日前，跳过训练")
        return
    target_cols = ["y_下月日均日前"]
    feature_cols, _ = get_feature_and_target_columns(df, target_cols)
    X = df[feature_cols].fillna(0)
    y = df[target_cols]

    X_train, X_val, X_test, y_train, y_val, y_test = time_based_split(
        X, y, train_ratio, val_ratio, test_ratio
    )
    y_tr = y_train["y_下月日均日前"].values
    y_va = y_val["y_下月日均日前"].values
    y_te = y_test["y_下月日均日前"].values

    lgb_params = config.get("models", {}).get("lightgbm", {})
    xgb_params = config.get("models", {}).get("xgboost", {})
    early = lgb_params.get("early_stopping_rounds", 50)

    # LightGBM
    lgb_model = train_lgb(X_train, y_tr, X_val, y_va, dict(lgb_params), early)
    lgb_model.save_model(str(out_models / "price_monthly_avg_lgb.txt"))
    val_m = regression_metrics(y_va, lgb_model.predict(X_val))
    test_m = regression_metrics(y_te, lgb_model.predict(X_test))
    logger.info(f"LightGBM 验证: {val_m}, 测试: {test_m}")

    # XGBoost
    xgb_model = train_xgb(X_train, y_tr, X_val, y_va, dict(xgb_params), xgb_params.get("early_stopping_rounds", 50))
    xgb_model.save_model(str(out_models / "price_monthly_avg_xgb.json"))
    val_m = regression_metrics(y_va, xgb_model.predict(X_val))
    test_m = regression_metrics(y_te, xgb_model.predict(X_test))
    logger.info(f"XGBoost 验证: {val_m}, 测试: {test_m}")

    pd.DataFrame([{"model": "lgb", **regression_metrics(y_va, lgb_model.predict(X_val))},
                  {"model": "xgb", **regression_metrics(y_va, xgb_model.predict(X_val))}]).to_csv(
        out_metrics / "price_monthly_val_metrics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([{"model": "lgb", **regression_metrics(y_te, lgb_model.predict(X_test))},
                  {"model": "xgb", **regression_metrics(y_te, xgb_model.predict(X_test))}]).to_csv(
        out_metrics / "price_monthly_test_metrics.csv", index=False, encoding="utf-8-sig"
    )
    logger.info(f"模型与指标已保存至 {out_models}, {out_metrics}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
