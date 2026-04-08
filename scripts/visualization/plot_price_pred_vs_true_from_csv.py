#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams


rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="从预测CSV绘制 pred vs true（小时级 96h）")
    p.add_argument("--csv", nargs="+", required=True, help="一个或多个CSV路径（需包含 datetime, price_da_pred, price_da_true）")
    p.add_argument("--out_dir", default="", help="输出目录（为空则写到 outputs/visualizations/price/）")
    return p.parse_args()


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = np.clip(np.abs(y_true), 1e-6, None)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    return mae, rmse, mape


def _plot_one(df: pd.DataFrame, title: str, out_path: Path) -> None:
    df = df.sort_values("datetime")
    y_true = df["price_da_true"].astype(float).to_numpy()
    y_pred = df["price_da_pred"].astype(float).to_numpy()
    mae, rmse, mape = _metrics(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(df["datetime"], y_true, label="真实值", linewidth=1.6, color="#2c3e50")
    ax.plot(df["datetime"], y_pred, label="预测值", linewidth=1.6, color="#e67e22")
    ax.set_title(f"{title}\nMAPE={mape:.2f}%  MAE={mae:.3f}  RMSE={rmse:.3f}", fontsize=12)
    ax.set_xlabel("时间")
    ax.set_ylabel("日前电价")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else (Path(__file__).resolve().parents[2] / "outputs" / "visualizations" / "price")
    out_dir.mkdir(parents=True, exist_ok=True)

    for csv_path_str in args.csv:
        csv_path = Path(csv_path_str)
        df = pd.read_csv(csv_path)
        if "datetime" not in df.columns:
            raise ValueError(f"{csv_path} 缺少 datetime 列")
        df["datetime"] = pd.to_datetime(df["datetime"])
        need = {"price_da_pred", "price_da_true"}
        miss = sorted(list(need - set(df.columns)))
        if miss:
            raise ValueError(f"{csv_path} 缺少列: {miss}")

        ref = str(df["reference_date"].iloc[0]) if "reference_date" in df.columns else ""
        title = f"电价小时级预测 vs 真实（96h）{(' reference_date=' + ref) if ref else ''}"
        out_path = out_dir / f"{csv_path.stem}.png"
        _plot_one(df, title, out_path)
        print(str(out_path))


if __name__ == "__main__":
    main()

