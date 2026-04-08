#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
仅使用 data/2023-2025全市场电价数据.xlsx（日前/实时）做日聚合与电价特征工程，
构造 D+1~D+4「日前高于实时」标签，训练 LGB+XGB 并输出 val/test 指标。
不合并能源表、不合并气温；特征仅为时间 + 日前/实时日度统计的滞后与滚动。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "scripts" / "training"))

import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from loguru import logger

from src.data.price_data_loader import PriceDataLoader
from src.da_vs_rt_price_only import build_prediction_table_price_only
from src.utils.config import load_config
from src.utils.logger import setup_logger
from price_train_common import (
    get_feature_and_target_columns,
    time_based_split,
    classification_metrics,
)

setup_logger()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="仅全市场 Excel 电价特征：日前vs实时方向性训练与指标")
    p.add_argument(
        "--excel",
        default="",
        help="全市场电价 xlsx 路径；空则使用 data/2023-2025全市场电价数据.xlsx",
    )
    p.add_argument(
        "--out_table",
        default="processed/features_engineered/price/prediction_table_da_vs_rt_price_only.parquet",
        help="输出的预测表 parquet（相对项目根）",
    )
    p.add_argument(
        "--out_metrics_dir",
        default="outputs/metrics/price",
        help="指标 CSV 输出目录",
    )
    p.add_argument(
        "--save_models_dir",
        default="",
        help="若非空则保存模型到此目录；空则不保存模型",
    )
    return p.parse_args()


def train_lgb_classification(X_train, y_train, X_val, y_val, params: dict, early_stopping: int):
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    model = lgb.train(
        params,
        train_data,
        num_boost_round=params.get("n_estimators", 500),
        valid_sets=[train_data, val_data],
        valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False), lgb.log_evaluation(period=0)],
    )
    return model


def train_xgb_classification(X_train, y_train, X_val, y_val, params: dict, early_stopping: int):
    model = xgb.XGBClassifier(
        objective=params.get("objective", "binary:logistic"),
        eval_metric=params.get("eval_metric", "logloss"),
        learning_rate=params.get("learning_rate", 0.05),
        max_depth=params.get("max_depth", 6),
        n_estimators=params.get("n_estimators", 500),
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


def main() -> None:
    args = _parse_args()
    logger.info("=" * 60)
    logger.info("仅全市场 Excel：日前 vs 实时方向性（电价特征）")
    logger.info("=" * 60)

    feat_cfg_path = project_root / "configs" / "features" / "price_features_config.yaml"
    feat_config = load_config(feat_cfg_path)
    train_cfg_path = project_root / "configs" / "training" / "price_model_config.yaml"
    train_config = load_config(train_cfg_path)
    split_cfg = train_config.get("split", {})
    train_ratio = float(split_cfg.get("train_ratio", 0.6))
    val_ratio = float(split_cfg.get("val_ratio", 0.2))

    data_cfg_path = project_root / "configs" / "data" / "price_data_config.yaml"
    data_cfg = load_config(data_cfg_path)
    loader_cfg = data_cfg.get("loader", {})
    proc_cfg = data_cfg.get("processor", {})

    if args.excel.strip():
        excel_file = Path(args.excel.strip())
        if not excel_file.is_absolute():
            excel_file = project_root / excel_file
    else:
        excel_file = project_root / "data" / loader_cfg.get(
            "price_excel", "2023-2025全市场电价数据.xlsx"
        )

    loader = PriceDataLoader(loader_cfg)
    market = loader.load_market_price_data(excel_file)
    if market.empty:
        raise ValueError("全市场电价表为空")

    pred_da_vs_rt = build_prediction_table_price_only(market, feat_config, proc_cfg)
    target_cols = [c for c in pred_da_vs_rt.columns if c.startswith("y_日前高于实时")]

    out_table = Path(args.out_table)
    if not out_table.is_absolute():
        out_table = project_root / out_table
    out_table.parent.mkdir(parents=True, exist_ok=True)
    pred_da_vs_rt.to_parquet(out_table, index=False)
    logger.info(f"已保存预测表: {out_table}, 形状 {pred_da_vs_rt.shape}")

    target_cols = da_rt_cols
    feature_cols, _ = get_feature_and_target_columns(pred_da_vs_rt, target_cols)
    X = pred_da_vs_rt[feature_cols].fillna(0)
    y = pred_da_vs_rt[target_cols]

    X_train, X_val, X_test, y_train, y_val, y_test = time_based_split(
        X, y, train_ratio, val_ratio, 1.0 - train_ratio - val_ratio
    )

    lgb_params = train_config.get("models_classification", {}).get("lightgbm", {})
    xgb_params = train_config.get("models_classification", {}).get("xgboost", {})
    early = lgb_params.get("early_stopping_rounds", 30)

    out_metrics = Path(args.out_metrics_dir)
    if not out_metrics.is_absolute():
        out_metrics = project_root / out_metrics
    out_metrics.mkdir(parents=True, exist_ok=True)

    all_val = []
    all_test = []
    save_dir = Path(args.save_models_dir) if args.save_models_dir.strip() else None
    if save_dir and not save_dir.is_absolute():
        save_dir = project_root / save_dir
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    for col in target_cols:
        logger.info(f"目标: {col}")
        y_tr = y_train[col].astype(int).values
        y_va = y_val[col].astype(int).values
        y_te = y_test[col].astype(int).values

        lgb_model = train_lgb_classification(X_train, y_tr, X_val, y_va, dict(lgb_params), early)
        horizon = col.replace("y_日前高于实时_D", "D+")
        if save_dir:
            lgb_model.save_model(str(save_dir / f"price_da_vs_rt_price_only_{horizon}_lgb.txt"))
        all_val.append(
            {
                "target": col,
                "model": "lgb",
                **classification_metrics(y_va, (lgb_model.predict(X_val) > 0.5).astype(int)),
            }
        )
        all_test.append(
            {
                "target": col,
                "model": "lgb",
                **classification_metrics(y_te, (lgb_model.predict(X_test) > 0.5).astype(int)),
            }
        )

        xgb_model = train_xgb_classification(
            X_train, y_tr, X_val, y_va, dict(xgb_params), xgb_params.get("early_stopping_rounds", 30)
        )
        if save_dir:
            xgb_model.save_model(str(save_dir / f"price_da_vs_rt_price_only_{horizon}_xgb.json"))
        all_val.append({"target": col, "model": "xgb", **classification_metrics(y_va, xgb_model.predict(X_val))})
        all_test.append({"target": col, "model": "xgb", **classification_metrics(y_te, xgb_model.predict(X_test))})

    val_path = out_metrics / "price_da_vs_rt_price_only_val_metrics.csv"
    test_path = out_metrics / "price_da_vs_rt_price_only_test_metrics.csv"
    pd.DataFrame(all_val).to_csv(val_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(all_test).to_csv(test_path, index=False, encoding="utf-8-sig")

    meta = {
        "task": "da_vs_rt_direction_price_only",
        "source": "data/2023-2025全市场电价数据.xlsx only (no energy, no temperature)",
        "prediction_table": str(out_table.relative_to(project_root)),
        "target_cols": target_cols,
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
    }
    (out_metrics / "price_da_vs_rt_price_only_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger.info(f"验证集指标: {val_path}")
    logger.info(f"测试集指标: {test_path}")
    print(f"saved_table={out_table}")
    print(f"saved_metrics_val={val_path}")
    print(f"saved_metrics_test={test_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
