#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[2]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="对比多个小时级预测CSV在同一96小时窗口的指标（overall + D+1..D+4）")
    p.add_argument("--reference_date", required=True, help="预测参考日 D（YYYY-MM-DD），评估窗口为 D+1 00:00 起 96 小时")
    p.add_argument("--pred_csvs", required=True, help="多个预测CSV路径，用逗号分隔；每个需含 datetime, price_da_pred")
    p.add_argument("--names", default="", help="模型名称列表（逗号分隔，和 pred_csvs 对齐；可为空自动用文件名）")
    p.add_argument("--true_parquet", default="processed/price_data/price_cleaned.parquet", help="真实值parquet路径")
    p.add_argument("--true_time_col", default="datetime", help="真实值时间列名")
    p.add_argument("--true_col", default="", help="真实值列名（为空则自动选第2列/常见候选）")
    p.add_argument("--out", default="", help="输出对比CSV（默认 outputs/metrics/price/）")
    return p.parse_args()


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


def _load_true(true_path: Path, time_col: str, true_col: str) -> pd.DataFrame:
    df = pd.read_parquet(true_path)
    if time_col not in df.columns and "datetime" in df.columns:
        time_col = "datetime"

    if true_col and true_col in df.columns:
        picked = true_col
    else:
        candidates = ["日前电价", "��ǰ���", "day_ahead_price", "price_da_true"]
        picked = next((c for c in candidates if c in df.columns), None)
        if picked is None:
            # 兜底：取第2列
            picked = df.columns[1]

    out = df[[time_col, picked]].rename(columns={time_col: "datetime", picked: "y_true"}).copy()
    out["datetime"] = pd.to_datetime(out["datetime"])
    out["y_true"] = pd.to_numeric(out["y_true"], errors="coerce")
    out = out.dropna(subset=["datetime", "y_true"]).drop_duplicates(subset=["datetime"])
    return out


def main() -> None:
    args = _parse_args()
    ref = pd.to_datetime(args.reference_date).normalize()
    hs = ref + pd.Timedelta(days=1)
    he = hs + pd.Timedelta(hours=96)

    pred_paths = [p.strip() for p in str(args.pred_csvs).split(",") if p.strip()]
    if not pred_paths:
        raise ValueError("pred_csvs 为空")
    names = [n.strip() for n in str(args.names).split(",") if n.strip()]
    if names and len(names) != len(pred_paths):
        raise ValueError("names 数量必须与 pred_csvs 对齐，或留空。")

    true_path = Path(args.true_parquet)
    if not true_path.is_absolute():
        true_path = project_root / true_path
    df_true = _load_true(true_path, args.true_time_col, args.true_col)
    df_true = df_true[(df_true["datetime"] >= hs) & (df_true["datetime"] < he)].copy()
    if len(df_true) != 96:
        raise ValueError(f"真实值窗口行数不为96：实际={len(df_true)}，窗口={hs}~{he}")

    rows: List[dict] = []
    for i, p in enumerate(pred_paths):
        pred_path = Path(p)
        if not pred_path.is_absolute():
            pred_path = project_root / pred_path
        dfp = pd.read_csv(pred_path)
        if "datetime" not in dfp.columns or "price_da_pred" not in dfp.columns:
            raise ValueError(f"{pred_path} 缺少 datetime/price_da_pred")
        dfp["datetime"] = pd.to_datetime(dfp["datetime"])
        dfp = dfp[(dfp["datetime"] >= hs) & (dfp["datetime"] < he)].copy()
        dfm = dfp[["datetime", "price_da_pred"]].merge(df_true, on="datetime", how="left")

        model_name = names[i] if names else pred_path.stem
        overall = _reg_metrics(dfm["y_true"].values, dfm["price_da_pred"].values)
        rows.append({"model": model_name, "scope": "overall", **overall})
        for di in range(4):
            ds = (ref + pd.Timedelta(days=di + 1)).normalize()
            de = ds + pd.Timedelta(days=1)
            dfd = dfm[(dfm["datetime"] >= ds) & (dfm["datetime"] < de)]
            mday = _reg_metrics(dfd["y_true"].values, dfd["price_da_pred"].values)
            rows.append({"model": model_name, "scope": f"D+{di+1}", **mday})

    out_df = pd.DataFrame(rows)
    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = project_root / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = project_root / "outputs" / "metrics" / "price"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"price_hourly_pred_compare_{ref.strftime('%Y%m%d')}_{stamp}.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(str(out_path))


if __name__ == "__main__":
    main()

