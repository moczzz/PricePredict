#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练 D+1~D+4 日前 vs 实时谁更高（二分类）。

默认：仅使用日前/实时电价（无能源、无气温），从全市场 Excel/CSV 构造特征，与「纯电价方向性」一致。
可选：--data 传入已生成的 prediction_table parquet（兼容旧流程）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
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
    load_price_prediction_table,
    get_feature_and_target_columns,
    time_based_split,
    classification_metrics,
)

setup_logger()

BUNDLE_DIR = project_root / "price_da_vs_rt_bundle"
DEFAULT_RAW = project_root / "data" / "2023-2025全市场电价数据.xlsx"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train D+1~D+4 日前>实时 二分类（LGB+XGB，默认纯电价特征）")
    p.add_argument(
        "--data",
        default="",
        help="已生成的 prediction_table_da_vs_rt*.parquet；若指定则不再从 --raw 构建",
    )
    p.add_argument(
        "--raw",
        default="",
        help="日前/实时电价 xlsx/xls/csv（多 sheet「日前」「实时」或单表含两列）；空则使用 data/2023-2025全市场电价数据.xlsx",
    )
    p.add_argument(
        "--out_model_dir",
        default=str(BUNDLE_DIR / "models" / "current"),
        help="模型输出目录",
    )
    p.add_argument(
        "--out_metrics_dir",
        default=str(BUNDLE_DIR / "metrics"),
        help="指标 CSV 输出目录",
    )
    p.add_argument(
        "--save_table",
        default="processed/features_engineered/price/prediction_table_da_vs_rt_price_only.parquet",
        help="从 raw 构建时可选保存预测表（相对项目根）；空字符串则不保存",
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
    logger.info("D+1~D+4 日前 vs 实时 分类（交付包，默认纯电价特征）")
    logger.info("=" * 60)

    config_path = project_root / "configs" / "training" / "price_model_config.yaml"
    config = load_config(config_path)
    split_cfg = config.get("split", {})
    train_ratio = float(split_cfg.get("train_ratio", 0.6))
    val_ratio = float(split_cfg.get("val_ratio", 0.2))
    test_ratio = float(split_cfg.get("test_ratio", 0.2))

    feat_config = load_config(project_root / "configs" / "features" / "price_features_config.yaml")
    data_cfg = load_config(project_root / "configs" / "data" / "price_data_config.yaml")
    loader_cfg = data_cfg.get("loader", {})
    proc_cfg = data_cfg.get("processor", {})

    out_models = Path(args.out_model_dir)
    if not out_models.is_absolute():
        out_models = project_root / out_models
    out_metrics = Path(args.out_metrics_dir)
    if not out_metrics.is_absolute():
        out_metrics = project_root / out_metrics
    out_models.mkdir(parents=True, exist_ok=True)
    out_metrics.mkdir(parents=True, exist_ok=True)

    pipeline_note = "parquet"
    if args.data.strip():
        data_path = Path(args.data.strip())
        if not data_path.is_absolute():
            data_path = project_root / data_path
        if not data_path.exists():
            raise FileNotFoundError(data_path)
        df = pd.read_parquet(data_path)
        pipeline_note = f"parquet:{data_path.name}"
    else:
        raw_path = Path(args.raw.strip()) if args.raw.strip() else DEFAULT_RAW
        if not raw_path.is_absolute():
            raw_path = project_root / raw_path
        if not raw_path.exists():
            raise FileNotFoundError(f"未找到电价文件: {raw_path}，请用 --raw 指定或放入 data/2023-2025全市场电价数据.xlsx")

        loader = PriceDataLoader(loader_cfg)
        market = loader.load_market_price_data(raw_path)
        df = build_prediction_table_price_only(market, feat_config, proc_cfg)
        pipeline_note = f"price_only:{raw_path.name}"

        if args.save_table.strip():
            st_path = Path(args.save_table.strip())
            if not st_path.is_absolute():
                st_path = project_root / st_path
            st_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(st_path, index=False)
            logger.info(f"已保存预测表: {st_path}")

    target_cols = [c for c in df.columns if c.startswith("y_日前高于实时")]
    if not target_cols:
        logger.warning("预测表中未找到 y_日前高于实时_* 列，跳过训练")
        return

    feature_cols, _ = get_feature_and_target_columns(df, target_cols)
    X = df[feature_cols].fillna(0)
    y = df[target_cols]

    X_train, X_val, X_test, y_train, y_val, y_test = time_based_split(
        X, y, train_ratio, val_ratio, test_ratio
    )

    lgb_params = config.get("models_classification", {}).get("lightgbm", {})
    xgb_params = config.get("models_classification", {}).get("xgboost", {})
    early = lgb_params.get("early_stopping_rounds", 30)

    all_val = []
    all_test = []

    for col in target_cols:
        logger.info(f"目标: {col}")
        y_tr = y_train[col].astype(int).values
        y_va = y_val[col].astype(int).values
        y_te = y_test[col].astype(int).values

        lgb_model = train_lgb_classification(X_train, y_tr, X_val, y_va, dict(lgb_params), early)
        horizon = col.replace("y_日前高于实时_D", "D+")
        lgb_model.save_model(str(out_models / f"price_da_vs_rt_{horizon}_lgb.txt"))
        all_val.append({"target": col, "model": "lgb", **classification_metrics(y_va, (lgb_model.predict(X_val) > 0.5).astype(int))})
        all_test.append({"target": col, "model": "lgb", **classification_metrics(y_te, (lgb_model.predict(X_test) > 0.5).astype(int))})

        xgb_model = train_xgb_classification(X_train, y_tr, X_val, y_va, dict(xgb_params), xgb_params.get("early_stopping_rounds", 30))
        xgb_model.save_model(str(out_models / f"price_da_vs_rt_{horizon}_xgb.json"))
        all_val.append({"target": col, "model": "xgb", **classification_metrics(y_va, xgb_model.predict(X_val))})
        all_test.append({"target": col, "model": "xgb", **classification_metrics(y_te, xgb_model.predict(X_test))})

    pd.DataFrame(all_val).to_csv(out_metrics / "price_da_vs_rt_val_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_test).to_csv(out_metrics / "price_da_vs_rt_test_metrics.csv", index=False, encoding="utf-8-sig")

    meta = {
        "task": "da_vs_rt_direction",
        "pipeline": "price_only_market" if not args.data.strip() else "parquet_table",
        "pipeline_detail": pipeline_note,
        "target_cols": target_cols,
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
        "horizons": ["D+1", "D+2", "D+3", "D+4"],
        "label": "1=日前日均价>实时日均价, 0=否则",
    }
    (out_models / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(f"模型与指标已保存至 {out_models}, {out_metrics}")
    print(f"saved_models_dir={out_models}")
    print(f"saved_metrics_val={out_metrics / 'price_da_vs_rt_val_metrics.csv'}")
    print(f"saved_metrics_test={out_metrics / 'price_da_vs_rt_test_metrics.csv'}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
