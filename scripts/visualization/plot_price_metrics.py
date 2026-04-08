#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
电价模型指标可视化：
1) D+1～D+4 日前电价 MAPE 柱状图（测试集）
2) 下月平均日前电价 MAPE 柱状图（验证/测试）
3) D+1～D+4 日前 vs 实时 方向性预测准确率条形图（测试集）
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rcParams


def setup_chinese_fonts():
    """尽量启用中文字体，避免乱码。"""
    rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"]
    rcParams["axes.unicode_minus"] = False


def plot_d14_mape_test(metrics_dir: Path, vis_dir: Path):
    df = pd.read_csv(metrics_dir / "price_d14_test_metrics.csv")
    df["horizon"] = df["target"].str.extract(r"D(\d)", expand=False)
    df = df.dropna(subset=["horizon"])
    df["horizon"] = df["horizon"].astype(int)
    pivot = df.pivot(index="horizon", columns="model", values="MAPE").sort_index()

    plt.figure(figsize=(6, 4))
    bar_width = 0.35
    x = pivot.index.values

    plt.bar(x - bar_width / 2, pivot["lgb"], width=bar_width, label="LightGBM")
    plt.bar(x + bar_width / 2, pivot["xgb"], width=bar_width, label="XGBoost")

    plt.xticks(x, [f"D+{h}" for h in x])
    plt.ylabel("MAPE (%)")
    plt.title("D+1～D+4 日前电价 MAPE（测试集）")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.3)

    for h in x:
        plt.text(
            h - bar_width / 2,
            pivot.loc[h, "lgb"] + 0.5,
            f"{pivot.loc[h, 'lgb']:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        plt.text(
            h + bar_width / 2,
            pivot.loc[h, "xgb"] + 0.5,
            f"{pivot.loc[h, 'xgb']:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    out_path = vis_dir / "price_d14_mape_test.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved:", out_path)


def plot_monthly_mape(metrics_dir: Path, vis_dir: Path):
    df_val = pd.read_csv(metrics_dir / "price_monthly_val_metrics.csv")
    df_test = pd.read_csv(metrics_dir / "price_monthly_test_metrics.csv")

    models = ["lgb", "xgb"]
    labels = ["LightGBM", "XGBoost"]
    x_pos = [0, 1]
    bar_width = 0.35

    plt.figure(figsize=(6, 4))
    val_map = df_val.set_index("model")["MAPE"]
    test_map = df_test.set_index("model")["MAPE"]

    plt.bar(
        [p - bar_width / 2 for p in x_pos],
        [val_map[m] for m in models],
        width=bar_width,
        label="验证集",
    )
    plt.bar(
        [p + bar_width / 2 for p in x_pos],
        [test_map[m] for m in models],
        width=bar_width,
        label="测试集",
    )

    plt.xticks(x_pos, labels)
    plt.ylabel("MAPE (%)")
    plt.title("下月平均日前电价 MAPE（验证/测试）")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.3)

    for i, m in enumerate(models):
        v = val_map[m]
        t = test_map[m]
        plt.text(i - bar_width / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        plt.text(i + bar_width / 2, t + 0.5, f"{t:.1f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    out_path = vis_dir / "price_monthly_mape.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved:", out_path)


def plot_da_vs_rt_accuracy_test(metrics_dir: Path, vis_dir: Path):
    df = pd.read_csv(metrics_dir / "price_da_vs_rt_test_metrics.csv")
    df["horizon"] = df["target"].str.extract(r"D(\d)", expand=False)
    df = df.dropna(subset=["horizon"])
    df["horizon"] = df["horizon"].astype(int)
    pivot = df.pivot(index="horizon", columns="model", values="accuracy").sort_index()

    plt.figure(figsize=(6, 4))
    bar_width = 0.35
    x = pivot.index.values

    plt.bar(x - bar_width / 2, pivot["lgb"], width=bar_width, label="LightGBM")
    plt.bar(x + bar_width / 2, pivot["xgb"], width=bar_width, label="XGBoost")

    plt.xticks(x, [f"D+{h}" for h in x])
    plt.ylabel("Accuracy")
    plt.ylim(0.4, 1.0)
    plt.title("D+1～D+4 日前 vs 实时 方向性预测准确率（测试集）")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.3)

    for h in x:
        for model, offset in [("lgb", -bar_width / 2), ("xgb", bar_width / 2)]:
            val = pivot.loc[h, model]
            plt.text(
                h + offset,
                val + 0.01,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    out_path = vis_dir / "price_da_vs_rt_accuracy_test.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved:", out_path)


def main():
    project_root = Path(__file__).resolve().parent.parent.parent
    metrics_dir = project_root / "outputs" / "metrics" / "price"
    vis_dir = project_root / "outputs" / "visualizations" / "price"
    vis_dir.mkdir(parents=True, exist_ok=True)

    setup_chinese_fonts()

    print("Using metrics dir:", metrics_dir)
    print("Saving figures to:", vis_dir)

    plot_d14_mape_test(metrics_dir, vis_dir)
    plot_monthly_mape(metrics_dir, vis_dir)
    plot_da_vs_rt_accuracy_test(metrics_dir, vis_dir)


if __name__ == "__main__":
    main()

