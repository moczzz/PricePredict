#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
电价特征与标签分析可视化脚本

基于 prediction_table_d14.parquet，绘制：
1) 主要特征缺失率柱状图
2) 主要特征分布直方图（电价 + 气温）
3) 标签（D+1～D+4 日前电价）分布直方图
4) 主要特征 vs 标签 相关性热力图

输出目录：outputs/visualizations/price/
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams


def setup_chinese_fonts():
    rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"]
    rcParams["axes.unicode_minus"] = False


def load_data(project_root: Path):
    feat_dir = project_root / "processed" / "features_engineered" / "price"
    d14_path = feat_dir / "prediction_table_d14.parquet"
    if not d14_path.exists():
        raise FileNotFoundError(f"未找到预测宽表: {d14_path}")

    df = pd.read_parquet(d14_path)
    label_cols = [c for c in df.columns if c.startswith("y_日前_D")]

    # 与前面分析脚本保持一致
    main_feature_candidates = [
        "日前_mean",
        "日前_std",
        "实时_mean",
        "实时_std",
        "气温_mean",
        "气温_min",
        "气温_max",
        "煤价_mean",
        "气价_mean",
        "B类负荷_mean",
        "西电出力_mean",
    ]
    main_features = [c for c in df.columns if c in main_feature_candidates]

    sub = df[main_features + label_cols].copy()
    return sub, main_features, label_cols


def plot_missing_bar(sub: pd.DataFrame, main_features, out_dir: Path):
    missing_pct = sub[main_features].isna().mean().sort_values(ascending=False) * 100

    plt.figure(figsize=(8, 4))
    x = np.arange(len(missing_pct))
    plt.bar(x, missing_pct.values, color="#66b3ff")
    plt.xticks(x, missing_pct.index, rotation=45, ha="right")
    plt.ylabel("缺失率 (%)")
    plt.title("主要特征缺失率")
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    for i, v in enumerate(missing_pct.values):
        plt.text(i, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    out_path = out_dir / "price_main_features_missing_pct.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved:", out_path)


def plot_feature_histograms(sub: pd.DataFrame, out_dir: Path):
    # 挑选几个最关键的连续特征：日前_mean、实时_mean、气温_mean、煤价_mean、气价_mean
    cols = [c for c in ["日前_mean", "实时_mean", "气温_mean", "煤价_mean", "气价_mean"] if c in sub.columns]
    if not cols:
        return

    n = len(cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    plt.figure(figsize=(4 * ncols, 3 * nrows))
    for i, col in enumerate(cols, start=1):
        plt.subplot(nrows, ncols, i)
        data = sub[col].dropna()
        plt.hist(data, bins=30, color="#99cc99", alpha=0.8)
        plt.title(col)
        plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / "price_main_features_hist.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved:", out_path)


def plot_label_histograms(sub: pd.DataFrame, label_cols, out_dir: Path):
    n = len(label_cols)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    plt.figure(figsize=(4 * ncols, 3 * nrows))
    for i, col in enumerate(label_cols, start=1):
        plt.subplot(nrows, ncols, i)
        data = sub[col].dropna()
        plt.hist(data, bins=30, color="#ffcc99", alpha=0.8)
        plt.title(col)
        plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / "price_labels_hist.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved:", out_path)


def plot_corr_heatmap(sub: pd.DataFrame, main_features, label_cols, out_dir: Path):
    df_corr = sub[main_features + label_cols].dropna().corr(method="pearson")
    corr_focus = df_corr.loc[main_features, label_cols]

    plt.figure(figsize=(1.5 * len(label_cols) + 2, 0.4 * len(main_features) + 2))
    im = plt.imshow(corr_focus.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Pearson r")

    plt.xticks(range(len(label_cols)), label_cols, rotation=45, ha="right")
    plt.yticks(range(len(main_features)), main_features)
    plt.title("主要特征与 D+1～D+4 日前电价的相关性")

    # 在格子中打印数值
    for i in range(len(main_features)):
        for j in range(len(label_cols)):
            v = corr_focus.iloc[i, j]
            plt.text(j, i, f"{v:.2f}", ha="center", va="center", color="black", fontsize=8)

    plt.tight_layout()
    out_path = out_dir / "price_feature_label_corr_heatmap.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved:", out_path)


def main():
    project_root = Path(__file__).resolve().parent.parent.parent
    vis_dir = project_root / "outputs" / "visualizations" / "price"
    vis_dir.mkdir(parents=True, exist_ok=True)

    setup_chinese_fonts()

    sub, main_features, label_cols = load_data(project_root)
    print("Loaded prediction_table_d14 subset:", sub.shape)
    print("Main features:", main_features)
    print("Labels:", label_cols)

    plot_missing_bar(sub, main_features, vis_dir)
    plot_feature_histograms(sub, vis_dir)
    plot_label_histograms(sub, label_cols, vis_dir)
    plot_corr_heatmap(sub, main_features, label_cols, vis_dir)


if __name__ == "__main__":
    main()

