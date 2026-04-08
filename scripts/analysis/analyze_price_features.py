#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
电价主要特征与标签的缺失情况、分布及相关性分析。

输出到控制台，并将结果写入:
- outputs/metrics/price/price_feature_missing_summary.csv
- outputs/metrics/price/price_feature_stats.csv
- outputs/metrics/price/price_label_stats.csv
- outputs/metrics/price/price_feature_label_corr.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    project_root = Path(__file__).resolve().parent.parent.parent
    feat_dir = project_root / "processed" / "features_engineered" / "price"
    out_dir = project_root / "outputs" / "metrics" / "price"
    out_dir.mkdir(parents=True, exist_ok=True)

    d14_path = feat_dir / "prediction_table_d14.parquet"
    if not d14_path.exists():
        raise FileNotFoundError(f"未找到预测宽表: {d14_path}")

    df = pd.read_parquet(d14_path)
    print("prediction_table_d14 shape:", df.shape)

    # 标签列
    label_cols = [c for c in df.columns if c.startswith("y_日前_D")]

    # 主要特征候选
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

    print("标签列:", label_cols)
    print("主要特征列:", main_features)

    sub = df[main_features + label_cols].copy()

    # 1) 缺失情况
    missing_ratio = sub.isna().mean().sort_values(ascending=False) * 100
    missing_df = missing_ratio.reset_index()
    missing_df.columns = ["column", "missing_pct"]
    missing_df.to_csv(out_dir / "price_feature_missing_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== 缺失率（%） ===")
    print(missing_ratio.to_string())

    # 2) 特征分布（描述性统计）
    feat_stats = sub[main_features].describe(percentiles=[0.25, 0.5, 0.75]).T
    feat_stats.to_csv(out_dir / "price_feature_stats.csv", encoding="utf-8-sig")
    print("\n=== 主要特征分布统计 ===")
    print(feat_stats)

    # 3) 标签分布
    label_stats = sub[label_cols].describe(percentiles=[0.25, 0.5, 0.75]).T
    label_stats.to_csv(out_dir / "price_label_stats.csv", encoding="utf-8-sig")
    print("\n=== 标签分布统计（D+1~D+4 日前） ===")
    print(label_stats)

    # 4) 特征与标签相关性
    corr_df = sub[main_features + label_cols].dropna().corr(method="pearson")
    corr_focus = corr_df.loc[main_features, label_cols]
    corr_focus.to_csv(out_dir / "price_feature_label_corr.csv", encoding="utf-8-sig")
    print("\n=== 主要特征与标签相关性（皮尔逊） ===")
    print(corr_focus.to_string(float_format=lambda x: f"{x: .3f}"))


if __name__ == "__main__":
    main()

