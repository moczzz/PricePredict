#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练 D+1~D+4 日前电价预测模型（滚动窗口 + MLP 神经网络）
"""
import sys
import argparse
import random
import pickle
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "scripts" / "training"))

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.data_latency import apply_latency_cutoff_by_reference
from price_train_common import (
    load_price_prediction_table,
    get_feature_and_target_columns,
    time_based_split,
    regression_metrics,
)

setup_logger()


def build_rolling_window_features(
    df: pd.DataFrame,
    base_feature_cols,
    window_size: int,
) -> pd.DataFrame:
    """
    将日级特征展开为滚动窗口特征：
    对每个 base feature 生成 [t, t-1, ..., t-window+1]。
    """
    out = df.copy()
    for col in base_feature_cols:
        if col not in out.columns:
            continue
        for lag in range(window_size):
            out[f"{col}_lag{lag}"] = out[col].shift(lag)
    return out


def train_mlp_multioutput(X_train, y_train, seed: int):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = MLPRegressor(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=64,
        learning_rate_init=1e-3,
        max_iter=800,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=seed,
    )
    model.fit(X_train_scaled, y_train)
    return model, scaler


def train_eval_single_horizon(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int,
    hidden_layers,
    alpha: float,
    max_iter: int = 600,
):
    """
    单 horizon 训练与验证（X/Y 双标准化），返回模型、scaler与验证集预测。
    """
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_tr = x_scaler.fit_transform(X_train)
    X_va = x_scaler.transform(X_val)
    y_tr = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    model = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        alpha=float(alpha),
        batch_size=64,
        learning_rate_init=8e-4,
        max_iter=int(max_iter),
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        random_state=seed,
    )
    model.fit(X_tr, y_tr)
    pred_val_scaled = model.predict(X_va)
    pred_val = y_scaler.inverse_transform(pred_val_scaled.reshape(-1, 1)).ravel()
    return model, x_scaler, y_scaler, pred_val


def parse_args():
    parser = argparse.ArgumentParser(description="Train D+1~D+4 day-ahead price models (rolling+NN)")
    parser.add_argument("--seed", type=int, default=42, help="random seed for LGBM/XGBoost")
    parser.add_argument(
        "--reference-date",
        type=str,
        default=None,
        help="预测参考日 D（YYYY-MM-DD），训练数据将截断到 D-5 12:00；默认使用今天",
    )
    parser.add_argument("--latency-days", type=float, default=5, help="数据滞后天数，默认 5")
    parser.add_argument("--cutoff-hour", type=int, default=12, help="截止小时，默认 12")
    parser.add_argument("--window-size", type=int, default=14, help="滚动窗口天数，默认 14")
    parser.add_argument(
        "--window-candidates",
        type=str,
        default="7,14,21,28",
        help="滚动窗口候选列表（逗号分隔），将自动选择验证集最优窗口",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    seed = args.seed
    reference_time = pd.Timestamp(args.reference_date) if args.reference_date else pd.Timestamp.today()

    # 设置随机种子，保证可复现但不同 seed 有差异
    np.random.seed(seed)
    random.seed(seed)
    logger.info("=" * 60)
    logger.info("D+1~D+4 日前电价预测模型训练（滚动窗口 + MLP 神经网络）")
    logger.info(f"随机种子: {seed}")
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

    df = load_price_prediction_table(project_root, "prediction_table_d14", config)
    if "date" in df.columns:
        df = apply_latency_cutoff_by_reference(
            df=df,
            time_col="date",
            reference_time=reference_time,
            latency_days=args.latency_days,
            cutoff_hour=args.cutoff_hour,
            desc="D+1~D+4 训练样本",
        )
    else:
        logger.warning("prediction_table_d14 缺少 date 列，跳过 D-5 12:00 截断")
    target_cols = [c for c in df.columns if c.startswith("y_日前_D")]
    if not target_cols:
        raise ValueError("预测表中未找到 y_日前_D1~D4 目标列")
    # 1) 先拿到基础特征列（去掉 date/目标）
    feature_cols, _ = get_feature_and_target_columns(df, target_cols)
    # 2) 自动选最优滚动窗口
    window_candidates = [int(x.strip()) for x in str(args.window_candidates).split(",") if x.strip()]
    if not window_candidates:
        window_candidates = [int(args.window_size)]

    best_window = None
    best_window_score = float("inf")
    for w in window_candidates:
        df_rw_try = build_rolling_window_features(df.sort_values("date"), feature_cols, window_size=w)
        df_rw_try = df_rw_try.dropna(subset=target_cols).reset_index(drop=True)
        if w > 1:
            df_rw_try = df_rw_try.iloc[w - 1 :].reset_index(drop=True)
        rw_feature_cols_try = [c for c in df_rw_try.columns if any(c.startswith(f"{f}_lag") for f in feature_cols)]
        X_try = df_rw_try[rw_feature_cols_try].fillna(0)
        y_try = df_rw_try[target_cols]
        X_tr, X_va, _, y_tr, y_va, _ = time_based_split(X_try, y_try, train_ratio, val_ratio, test_ratio)

        mape_list = []
        for i, col in enumerate(target_cols):
            _, _, _, pred_va = train_eval_single_horizon(
                X_tr,
                y_tr[col].values,
                X_va,
                y_va[col].values,
                seed=seed,
                hidden_layers=(256, 128),
                alpha=1e-4,
                max_iter=450,
            )
            m = regression_metrics(y_va[col].values, pred_va)
            mape_list.append(float(m["MAPE"]))
        avg_mape = float(np.mean(mape_list))
        logger.info(f"窗口候选 {w} 天，验证集平均 MAPE={avg_mape:.4f}")
        if avg_mape < best_window_score:
            best_window_score = avg_mape
            best_window = w

    logger.info(f"自动选择滚动窗口: {best_window} 天 (val avg MAPE={best_window_score:.4f})")

    # 3) 用最优窗口正式训练/评估
    df_rw = build_rolling_window_features(df.sort_values("date"), feature_cols, window_size=int(best_window))
    df_rw = df_rw.dropna(subset=target_cols).reset_index(drop=True)
    if int(best_window) > 1:
        df_rw = df_rw.iloc[int(best_window) - 1 :].reset_index(drop=True)

    rw_feature_cols = [c for c in df_rw.columns if any(c.startswith(f"{f}_lag") for f in feature_cols)]
    X = df_rw[rw_feature_cols].fillna(0)
    y = df_rw[target_cols]
    X_train, X_val, X_test, y_train, y_val, y_test = time_based_split(X, y, train_ratio, val_ratio, test_ratio)

    hidden_candidates = [(256, 128), (256, 128, 64)]
    alpha_candidates = [1e-4, 5e-4]

    all_val_metrics = []
    all_test_metrics = []
    model_meta = []

    for col in target_cols:
        logger.info(f"目标: {col}（神经网络调参）")
        y_tr = y_train[col].values
        y_va = y_val[col].values
        y_te = y_test[col].values

        best = {"mape": float("inf"), "hidden": None, "alpha": None, "model": None, "x_scaler": None, "y_scaler": None}
        for hidden in hidden_candidates:
            for alpha in alpha_candidates:
                model, x_scaler, y_scaler, pred_val = train_eval_single_horizon(
                    X_train,
                    y_tr,
                    X_val,
                    y_va,
                    seed=seed,
                    hidden_layers=hidden,
                    alpha=alpha,
                    max_iter=700,
                )
                val_m = regression_metrics(y_va, pred_val)
                if float(val_m["MAPE"]) < best["mape"]:
                    best.update(
                        {
                            "mape": float(val_m["MAPE"]),
                            "hidden": hidden,
                            "alpha": alpha,
                            "model": model,
                            "x_scaler": x_scaler,
                            "y_scaler": y_scaler,
                        }
                    )

        # 用最佳模型评估 test
        pred_val = best["y_scaler"].inverse_transform(
            best["model"].predict(best["x_scaler"].transform(X_val)).reshape(-1, 1)
        ).ravel()
        pred_test = best["y_scaler"].inverse_transform(
            best["model"].predict(best["x_scaler"].transform(X_test)).reshape(-1, 1)
        ).ravel()
        val_m = regression_metrics(y_va, pred_val)
        test_m = regression_metrics(y_te, pred_test)
        all_val_metrics.append({"target": col, "model": "nn_rolling_tuned", **val_m})
        all_test_metrics.append({"target": col, "model": "nn_rolling_tuned", **test_m})
        model_meta.append(
            {
                "target": col,
                "best_hidden": str(best["hidden"]),
                "best_alpha": best["alpha"],
                "best_val_mape": best["mape"],
                "window_size": best_window,
            }
        )

        horizon = col.replace("y_日前_D", "D+")
        with open(out_models / f"price_d14_nn_rolling_{horizon}.pkl", "wb") as f:
            pickle.dump(
                {
                    "model": best["model"],
                    "x_scaler": best["x_scaler"],
                    "y_scaler": best["y_scaler"],
                    "features": rw_feature_cols,
                    "window_size": best_window,
                    "target": col,
                },
                f,
            )

    pd.DataFrame(model_meta).to_csv(
        out_models / "price_d14_nn_rolling_tuning_summary.csv", index=False, encoding="utf-8-sig"
    )

    pd.DataFrame(all_val_metrics).to_csv(out_metrics / "price_d14_val_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_test_metrics).to_csv(out_metrics / "price_d14_test_metrics.csv", index=False, encoding="utf-8-sig")
    logger.info(f"模型（NN+滚动窗口）已保存至 {out_models}")
    logger.info(f"指标已保存至 {out_metrics}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
