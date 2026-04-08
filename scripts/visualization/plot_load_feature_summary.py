#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
负荷特征工程可视化：特征类型饼图 + 关键特征与目标相关性系数图
"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 中文显示
rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

# 特征类型定义（与 load_feature_engineer 一致）
TIME_FEATURES = [
    "time_point", "year", "month", "day", "weekday", "is_weekend",
    "day_of_year", "week_of_year", "is_holiday", "season", "hour", "minute",
    "peak_valley_flat", "is_workday",
]
LAG_FEATURES = ["lag_1d", "lag_7d"]
ROLLING_FEATURES = [
    "rolling_mean_7d", "rolling_std_7d", "rolling_max_7d", "rolling_min_7d", "rolling_median_7d",
    "rolling_mean_30d", "rolling_std_30d", "rolling_max_30d", "rolling_min_30d", "rolling_median_30d",
]
OTHER_FEATURES = ["is_market"]  # 统一模型才有
TEMP_FEATURES = ["temp_rolling_mean_24h", "temp_rolling_mean_7d"]  # 有气温数据时才有


def get_feature_type_counts(include_market_marker=False, include_temp=False):
    """返回各类型特征数量，用于饼图。"""
    counts = {
        "时间特征": len(TIME_FEATURES),
        "滞后特征": len(LAG_FEATURES),
        "滚动特征": len(ROLLING_FEATURES),
    }
    if include_market_marker:
        counts["来源标记"] = len(OTHER_FEATURES)
    if include_temp:
        counts["气温特征"] = len(TEMP_FEATURES)
    return counts


def plot_feature_type_pie(save_dir: Path, include_market_marker=False, include_temp=False):
    """绘制特征类型数量饼图。"""
    counts = get_feature_type_counts(include_market_marker, include_temp)
    labels = list(counts.keys())
    sizes = list(counts.values())
    colors = ["#ff9999", "#66b3ff", "#99ff99", "#ffcc99", "#ff99cc"][: len(labels)]
    explode = [0.02] * len(labels)

    fig, ax = plt.subplots(figsize=(7, 6))
    wedges, texts, autotexts = ax.pie(
        sizes,
        explode=explode,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 11},
    )
    for t in autotexts:
        t.set_fontsize(10)
    ax.set_title("负荷特征工程 · 各类特征数量占比", fontsize=14, pad=12)
    plt.tight_layout()
    out_path = save_dir / "load_feature_type_pie.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def load_feature_data_for_correlation(project_root: Path, max_rows=500_000):
    """
    尝试加载特征数据用于相关性计算：
    1) market_features.parquet
    2) 否则 market_load_cleaned.parquet + 内存内构建特征
    3) 否则生成合成数据（同列名）
    """
    features_path = project_root / "processed" / "features_engineered" / "load" / "market_features.parquet"
    cleaned_path = project_root / "processed" / "load_data" / "market_load_cleaned.parquet"

    if features_path.exists():
        df = pd.read_parquet(features_path)
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=42)
        return df, "market_features"

    if cleaned_path.exists():
        df = pd.read_parquet(cleaned_path)
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=42)
        try:
            from src.features import LoadFeatureEngineer
            from src.utils.config import load_config
            config_path = project_root / "configs" / "features" / "load_features_config.yaml"
            config = load_config(config_path) if config_path.exists() else {}
            engineer = LoadFeatureEngineer(config.get("engineer", {}))
            df = engineer.build_time_features(df)
            df = engineer.build_lag_features(df, target_column="load", group_columns=None)
            df = engineer.build_rolling_features(df, target_column="load", group_columns=None)
            return df, "market_cleaned_built"
        except Exception:
            return None, None

    # 合成数据：与真实特征表同结构的列，用于展示图表形式
    all_feat = TIME_FEATURES + LAG_FEATURES + ROLLING_FEATURES
    n = 5000
    np.random.seed(42)
    data = {}
    data["load"] = np.random.randn(n).cumsum() + 80000
    data["time_point"] = np.tile(np.arange(96), (n + 95) // 96)[:n]
    for col in all_feat:
        if col == "time_point":
            continue
        if col == "hour":
            data[col] = data["time_point"] // 4
        elif col == "minute":
            data[col] = (data["time_point"] % 4) * 15
        else:
            data[col] = np.random.randn(n)
    df = pd.DataFrame(data)
    return df, "synthetic"


def plot_correlation_with_target(df: pd.DataFrame, target_column: str = "load", top_n=20, save_dir: Path = None):
    """绘制关键特征与目标变量的相关系数图（横向条形，按绝对值排序取 top_n）。"""
    numeric = df.select_dtypes(include=[np.number]).copy()
    if target_column not in numeric.columns:
        return None
    feature_cols = [c for c in numeric.columns if c != target_column]
    # 去掉常量列并填充 NaN
    var_ok = [c for c in feature_cols if numeric[c].nunique() > 1]
    if not var_ok:
        return None
    numeric = numeric[[target_column] + var_ok].fillna(numeric[[target_column] + var_ok].mean())
    y = numeric[target_column].values.astype(float)
    # 逐列计算 Pearson 相关系数，避免 corrwith 在极端列上的报错
    corr_dict = {}
    for c in var_ok:
        x = numeric[c].values.astype(float)
        if np.std(x) < 1e-10 or np.std(y) < 1e-10:
            continue
        r = np.corrcoef(x, y)[0, 1]
        if np.isfinite(r):
            corr_dict[c] = r
    if not corr_dict:
        return None
    corr = pd.Series(corr_dict)
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
    plot_series = corr.head(top_n)

    fig, ax = plt.subplots(figsize=(9, max(6, len(plot_series) * 0.28)))
    colors = ["#2ecc71" if x >= 0 else "#e74c3c" for x in plot_series.values]
    y_pos = np.arange(len(plot_series))
    ax.barh(y_pos, plot_series.values, color=colors, height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_series.index, fontsize=10)
    ax.set_xlabel("与目标 (load) 的相关系数", fontsize=11)
    ax.set_title("关键特征与负荷目标的相关性（Pearson）", fontsize=13, pad=10)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlim(-1.05, 1.05)
    plt.tight_layout()
    out_path = save_dir / "load_feature_target_correlation.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def main():
    save_dir = project_root / "outputs" / "visualizations" / "load"
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. 特征类型饼图（标准 26 维：时间+滞后+滚动）
    plot_feature_type_pie(save_dir, include_market_marker=False, include_temp=False)
    print(f"已保存：特征类型饼图 -> {save_dir / 'load_feature_type_pie.png'}")

    # 2. 关键特征与目标相关性图
    df, source = load_feature_data_for_correlation(project_root)
    if df is not None:
        plot_correlation_with_target(df, target_column="load", top_n=20, save_dir=save_dir)
        print(f"已保存：特征-目标相关性图 -> {save_dir / 'load_feature_target_correlation.png'} (数据来源: {source})")
    else:
        print("未找到特征数据，已跳过相关性图。请先运行数据处理与特征工程脚本。")

    return save_dir


if __name__ == "__main__":
    main()
