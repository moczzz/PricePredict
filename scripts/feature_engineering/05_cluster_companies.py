#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
对所有企业进行聚类，并输出 company -> cluster_id 映射表。

默认使用企业在全年数据上的“96点平均日曲线”作为聚类输入向量：
  1) 对 (company, time_point) 求 load 均值，得到每企业 96 维向量
  2) 可选做按企业均值归一化（突出曲线形状，削弱量级差异）
  3) StandardScaler + PCA + KMeans

输出：
  - 映射表 parquet：processed/features_engineered/load/company_cluster_mapping.parquet
  - 模型 pipeline joblib：models/clustering/company_kmeans_pipeline.joblib
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import argparse
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.logger import setup_logger

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import joblib


def _kmeans_n_init() -> int:
    """
    兼容不同 sklearn 版本：
    - sklearn>=1.4 支持 n_init="auto"
    - 更早版本只接受 int
    这里统一返回 int，避免在旧版本报错。
    """
    return 10


def _safe_mode(series: pd.Series):
    """取众数（无众数则退化为首个非空值）。"""
    s = series.dropna()
    if s.empty:
        return None
    m = s.mode()
    if len(m) > 0:
        return m.iloc[0]
    return s.iloc[0]


def build_company_profile_matrix(
    df: pd.DataFrame,
    company_col: str = "company",
    time_col: str = "time_point",
    value_col: str = "load",
    normalize: str = "mean",
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    生成企业画像矩阵（companies x 96）。

    normalize:
      - "mean": 每企业向量除以其均值（推荐，聚类更关注形状）
      - "zscore": 每企业向量做 z-score
      - "none": 不做按企业归一化
    """
    if company_col not in df.columns:
        raise ValueError(f"缺少列: {company_col}")
    if time_col not in df.columns:
        raise ValueError(f"缺少列: {time_col}")
    if value_col not in df.columns:
        raise ValueError(f"缺少列: {value_col}")

    logger.info("按 (company, time_point) 计算 load 均值，构造 96 维向量")
    profile = (
        df.groupby([company_col, time_col], observed=True)[value_col]
        .mean()
        .unstack(time_col)
    )

    # 确保列为 0..95
    expected_cols = list(range(96))
    profile = profile.reindex(columns=expected_cols)

    # 缺失填充：用该企业均值填充；若企业全缺失（极端情况）则填 0
    row_mean = profile.mean(axis=1)
    profile = profile.T.fillna(row_mean).T
    profile = profile.fillna(0.0)

    if normalize not in {"mean", "zscore", "none"}:
        raise ValueError("normalize 仅支持: mean | zscore | none")

    if normalize == "mean":
        denom = profile.mean(axis=1).replace(0, np.nan)
        profile = profile.div(denom, axis=0).fillna(0.0)
    elif normalize == "zscore":
        mu = profile.mean(axis=1)
        sigma = profile.std(axis=1).replace(0, np.nan)
        profile = profile.sub(mu, axis=0).div(sigma, axis=0).fillna(0.0)

    X = profile.to_numpy(dtype=np.float32, copy=True)

    # 将列名改成可读形式
    profile.columns = [f"profile_t{c:02d}" for c in expected_cols]
    profile.index.name = company_col
    return profile, X


def choose_k_by_silhouette(
    X: np.ndarray,
    k_min: int,
    k_max: int,
    random_state: int = 42,
) -> Tuple[int, pd.DataFrame]:
    """用 silhouette 在区间内选择最优 K。"""
    if k_min < 2:
        raise ValueError("k_min 必须 >= 2")
    if k_max < k_min:
        raise ValueError("k_max 必须 >= k_min")

    rows = []
    best_k = None
    best_score = -np.inf

    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=_kmeans_n_init(), random_state=random_state)
        labels = km.fit_predict(X)
        score = silhouette_score(X, labels)
        rows.append({"k": k, "silhouette": float(score)})
        if score > best_score:
            best_k = k
            best_score = score

    scores_df = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
    assert best_k is not None
    logger.info(f"silhouette 选择最优聚类数: k={best_k}, score={best_score:.4f}")
    return best_k, scores_df


def fit_cluster_pipeline(
    X: np.ndarray,
    k: int,
    pca_components: int = 10,
    random_state: int = 42,
) -> Tuple[Pipeline, np.ndarray]:
    # PCA 维度需要合理
    max_comp = int(min(X.shape[0], X.shape[1]))
    n_comp = int(pca_components)
    if n_comp <= 0:
        n_comp = min(10, max_comp)
    n_comp = min(n_comp, max_comp)

    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_comp, random_state=random_state)),
            ("kmeans", KMeans(n_clusters=int(k), n_init=_kmeans_n_init(), random_state=random_state)),
        ]
    )
    labels = pipe.fit_predict(X)
    return pipe, labels


def main():
    setup_logger()

    parser = argparse.ArgumentParser(description="对企业进行聚类并输出 cluster 映射表")
    parser.add_argument(
        "--input",
        default="processed/load_data/company_load_cleaned.parquet",
        help="企业长表数据 parquet（需包含 company/time_point/load）",
    )
    parser.add_argument(
        "--output-mapping",
        default="processed/features_engineered/load/company_cluster_mapping.parquet",
        help="输出 company->cluster_id 映射表 parquet",
    )
    parser.add_argument(
        "--output-model",
        default="models/clustering/company_kmeans_pipeline.joblib",
        help="输出聚类模型 pipeline（joblib）",
    )
    parser.add_argument("--k", type=int, default=0, help="聚类数；<=0 时自动选择")
    parser.add_argument("--k-min", type=int, default=2, help="自动选 K 的下界")
    parser.add_argument("--k-max", type=int, default=12, help="自动选 K 的上界")
    parser.add_argument(
        "--normalize",
        choices=["mean", "zscore", "none"],
        default="mean",
        help="按企业归一化方式",
    )
    parser.add_argument("--pca-components", type=int, default=10, help="PCA 维度（<=0 自动）")
    parser.add_argument("--random-state", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    input_path = project_root / args.input
    output_mapping_path = project_root / args.output_mapping
    output_model_path = project_root / args.output_model

    logger.info(f"读取数据: {input_path}")
    df = pd.read_parquet(input_path)
    logger.info(f"数据形状: {df.shape}")

    profile_df, X = build_company_profile_matrix(
        df,
        company_col="company",
        time_col="time_point",
        value_col="load",
        normalize=args.normalize,
    )

    n_companies = profile_df.shape[0]
    logger.info(f"企业数: {n_companies}，画像维度: {profile_df.shape[1]}")

    if args.k and args.k > 0:
        k = int(args.k)
        silhouette_df: Optional[pd.DataFrame] = None
        logger.info(f"使用指定聚类数 k={k}")
    else:
        k, silhouette_df = choose_k_by_silhouette(
            X, k_min=int(args.k_min), k_max=int(args.k_max), random_state=int(args.random_state)
        )

    pipe, labels = fit_cluster_pipeline(
        X, k=k, pca_components=int(args.pca_components), random_state=int(args.random_state)
    )

    # company_code 作为附加信息（可选）
    company_code_map = None
    if "company_code" in df.columns:
        company_code_map = df.groupby("company", observed=True)["company_code"].apply(_safe_mode)

    mapping = pd.DataFrame(
        {
            "company": profile_df.index.astype(str),
            "cluster_id": labels.astype(int),
            "cluster_k": int(k),
        }
    )
    if company_code_map is not None:
        mapping = mapping.merge(
            company_code_map.rename("company_code").reset_index(),
            on="company",
            how="left",
        )

    # 聚类规模统计
    size_df = mapping["cluster_id"].value_counts().sort_index().rename("n_companies").reset_index()
    size_df = size_df.rename(columns={"index": "cluster_id"})
    logger.info("聚类规模（每类企业数）:")
    logger.info("\n" + size_df.to_string(index=False))

    # 输出
    output_mapping_path.parent.mkdir(parents=True, exist_ok=True)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)

    mapping.to_parquet(output_mapping_path, index=False)
    logger.info(f"映射表已保存: {output_mapping_path}")

    joblib.dump(
        {
            "pipeline": pipe,
            "normalize": args.normalize,
            "pca_components": int(pipe.named_steps["pca"].n_components_),
            "k": int(k),
            "profile_columns": list(profile_df.columns),
        },
        output_model_path,
    )
    logger.info(f"聚类模型已保存: {output_model_path}")

    if silhouette_df is not None:
        silhouette_out = output_mapping_path.with_name("company_cluster_silhouette_scores.csv")
        silhouette_df.to_csv(silhouette_out, index=False, encoding="utf-8-sig")
        logger.info(f"silhouette 评估结果已保存: {silhouette_out}")


if __name__ == "__main__":
    main()

