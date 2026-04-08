#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="用 D+1~D+4 的 XGB 模型绘制预测 vs 真实（4天日均价）")
    p.add_argument("--reference_date", required=True, help="预测参考日 D（YYYY-MM-DD）")
    p.add_argument(
        "--prediction_table",
        default="processed/features_engineered/price/prediction_table_d14.parquet",
        help="特征与标签表（parquet）",
    )
    p.add_argument("--models_dir", default="models/price_models", help="模型目录（含 price_d14_D+1_xgb.json 等）")
    p.add_argument("--latency_days", type=int, default=5, help="数据滞后天数（默认5，对应 D-5）")
    p.add_argument("--out_png", default="", help="输出PNG路径（默认 outputs/visualizations/price/ 自动命名）")
    p.add_argument("--out_csv", default="", help="输出CSV路径（默认 outputs/predictions/price/ 自动命名）")
    return p.parse_args()


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(str(path))
    return pd.read_parquet(path)


def _load_xgb_models(models_dir: Path) -> Dict[str, "xgb.XGBRegressor"]:
    import xgboost as xgb

    out: Dict[str, xgb.XGBRegressor] = {}
    for horizon in ["D+1", "D+2", "D+3", "D+4"]:
        p = models_dir / f"price_d14_{horizon}_xgb.json"
        if not p.exists():
            raise FileNotFoundError(f"缺少模型文件：{p}")
        m = xgb.XGBRegressor()
        m.load_model(str(p))
        out[horizon] = m
    return out


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if y_true.size == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan")}
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = np.clip(np.abs(y_true), 1e-6, None)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def _predict_one_row(model, row: pd.DataFrame) -> float:
    """
    兼容历史训练时“特征列选择口径不同”导致的 feature_names mismatch：
    以模型内部记录的 feature_names 为准，从 row 中按需取列；缺失则补 0。
    """
    booster = model.get_booster()
    req = booster.feature_names
    if not req:
        return float(model.predict(row)[0])
    X = row.copy()
    for c in req:
        if c not in X.columns:
            X[c] = 0.0
    X = X[req].fillna(0)
    return float(model.predict(X)[0])


def main() -> None:
    args = _parse_args()

    ref = pd.to_datetime(args.reference_date).normalize()
    feature_date = (ref - pd.Timedelta(days=int(args.latency_days))).normalize()

    table_path = Path(args.prediction_table)
    if not table_path.is_absolute():
        table_path = project_root / table_path
    df = _read_parquet(table_path)
    if "date" not in df.columns:
        raise ValueError("prediction_table_d14 缺少 date 列")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    row = df[df["date"] == feature_date]
    if row.empty:
        raise ValueError(f"找不到 feature_date={feature_date.date()} 的样本行（来自 reference_date={ref.date()} 的 D-5）")
    row = row.sort_values("date").tail(1)

    target_cols = [f"y_日前_D{i}" for i in [1, 2, 3, 4]]
    for c in target_cols:
        if c not in df.columns:
            raise ValueError(f"prediction_table_d14 缺少目标列：{c}")

    # 注意：历史训练脚本可能将部分以 y_ 开头的列也当作特征（如 “日前高于实时” 标签）。
    # 这里不强行规定特征集合，直接把整行（除 date）都带上，再由模型的 feature_names 决定最终取哪些列。
    X_row = row.drop(columns=["date"]).copy()
    # 数值化（XGBoost 需要数值输入）
    for c in X_row.columns:
        if pd.api.types.is_numeric_dtype(X_row[c]):
            continue
        X_row[c] = pd.to_numeric(X_row[c], errors="coerce")
    X_row = X_row.fillna(0)

    models_dir = Path(args.models_dir)
    if not models_dir.is_absolute():
        models_dir = project_root / models_dir
    models = _load_xgb_models(models_dir)

    preds = {}
    for i, horizon in enumerate(["D+1", "D+2", "D+3", "D+4"], start=1):
        preds[horizon] = _predict_one_row(models[horizon], X_row)

    true = {
        "D+1": float(row["y_日前_D1"].values[0]),
        "D+2": float(row["y_日前_D2"].values[0]),
        "D+3": float(row["y_日前_D3"].values[0]),
        "D+4": float(row["y_日前_D4"].values[0]),
    }

    out_rows: List[dict] = []
    for i, h in enumerate(["D+1", "D+2", "D+3", "D+4"], start=1):
        out_rows.append(
            {
                "reference_date": ref.strftime("%Y-%m-%d"),
                "feature_date": feature_date.strftime("%Y-%m-%d"),
                "target_day": (ref + pd.Timedelta(days=i)).strftime("%Y-%m-%d"),
                "horizon": h,
                "price_da_true_daily_mean": true[h],
                "price_da_pred_daily_mean": preds[h],
            }
        )
    out_df = pd.DataFrame(out_rows)

    metrics = _reg_metrics(out_df["price_da_true_daily_mean"].values, out_df["price_da_pred_daily_mean"].values)

    # 输出 CSV
    if args.out_csv:
        out_csv = Path(args.out_csv)
        if not out_csv.is_absolute():
            out_csv = project_root / out_csv
        out_csv.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = project_root / "outputs" / "predictions" / "price"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        out_csv = out_dir / f"price_d14_xgb_pred_vs_true_{ref.strftime('%Y%m%d')}_{stamp}.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 绘图 PNG
    if args.out_png:
        out_png = Path(args.out_png)
        if not out_png.is_absolute():
            out_png = project_root / out_png
        out_png.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = project_root / "outputs" / "visualizations" / "price"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        out_png = out_dir / f"price_d14_xgb_pred_vs_true_{ref.strftime('%Y%m%d')}_{stamp}.png"

    import matplotlib.pyplot as plt
    from matplotlib import rcParams

    # Windows 常见中文字体兜底，避免标题中文变成方块（若环境缺字体则不影响出图）
    rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    rcParams["axes.unicode_minus"] = False

    for style_name in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"):
        try:
            plt.style.use(style_name)
            break
        except OSError:
            continue

    xs = out_df["target_day"].tolist()
    y_true = out_df["price_da_true_daily_mean"].values
    y_pred = out_df["price_da_pred_daily_mean"].values

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.plot(xs, y_pred, marker="o", linewidth=2.0, label="Pred (XGB)")
    ax.plot(xs, y_true, marker="o", linewidth=1.8, alpha=0.85, label="True")
    ax.set_xlabel("Target day")
    ax.set_ylabel("Day-ahead price (daily mean)")
    ax.set_title(
        f"D+1~D+4 日前电价（日均价）: XGB 预测 vs 真实\n"
        f"reference_date={ref.strftime('%Y-%m-%d')}  feature_date(D-5)={feature_date.strftime('%Y-%m-%d')}  "
        f"MAPE={metrics['MAPE']:.2f}%  MAE={metrics['MAE']:.2f}"
    )
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_png, dpi=170)
    plt.close(fig)

    print(str(out_csv))
    print(str(out_png))


if __name__ == "__main__":
    main()

