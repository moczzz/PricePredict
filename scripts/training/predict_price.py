#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
电价预测脚本：加载已训练模型，对最新特征做 D+1～D+4 日前、下月平均、日前vs实时 预测并输出 CSV。
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from loguru import logger

from src.utils.config import load_config
from src.utils.logger import setup_logger


def load_table(project_root: Path, rel_path: str) -> pd.DataFrame:
    p = project_root / rel_path
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


def main():
    setup_logger()
    logger.info("电价预测：加载特征与模型，输出预测结果")

    config_path = project_root / "configs" / "training" / "price_model_config.yaml"
    config = load_config(config_path)
    data_dir = Path(config.get("data", {}).get("features_dir", "processed/features_engineered/price"))
    models_dir = Path(config.get("output", {}).get("models_dir", "models/price_models"))
    out_dir = Path(config.get("output", {}).get("metrics_dir", "outputs/metrics/price"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 使用 D14 表获取特征列（与训练一致）
    df_d14 = load_table(project_root, str(data_dir / "prediction_table_d14.parquet"))
    if df_d14.empty:
        logger.warning("未找到 prediction_table_d14.parquet，请先运行 01_build_price_features.py")
        return
    target_cols_d14 = [c for c in df_d14.columns if c.startswith("y_日前_D")]
    feature_cols = [c for c in df_d14.columns if c not in {"date"} and not c.startswith("y_") and pd.api.types.is_numeric_dtype(df_d14[c])]
    X = df_d14[feature_cols].fillna(0)

    # 取最近 N 条做预测（或全部）
    n_last = int(np.clip(len(X), 0, 500))
    X_pred = X.iloc[-n_last:] if n_last else X

    results = []
    # D+1～D+4 日前
    for horizon in ["D+1", "D+2", "D+3", "D+4"]:
        for algo, ext in [("lgb", "txt"), ("xgb", "json")]:
            path = models_dir / f"price_d14_{horizon}_{algo}.{ext}"
            if not path.exists():
                continue
            if algo == "lgb":
                model = lgb.Booster(model_file=str(path))
                pred = model.predict(X_pred)
            else:
                model = xgb.XGBRegressor()
                model.load_model(str(path))
                pred = model.predict(X_pred)
            results.append({"horizon": horizon, "model": algo, "predictions": pred})

    if results:
        # 简单汇总：按最后一行的 D+1～D+4 输出
        out = []
        for r in results:
            out.append({"target": f"{r['horizon']}_{r['model']}", "last_pred": float(r["predictions"][-1]) if len(r["predictions"]) else np.nan})
        pd.DataFrame(out).to_csv(out_dir / "price_d14_last_predictions.csv", index=False, encoding="utf-8-sig")
        logger.info(f"D+1～D+4 预测已写入 {out_dir / 'price_d14_last_predictions.csv'}")

    # 下月平均、日前vs实时 可类似加载对应表与模型做预测，此处仅示意
    logger.info("预测完成")


if __name__ == "__main__":
    main()
