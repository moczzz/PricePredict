#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
创建“真正的一行=一个(date, company)”的企业宽表，并把时点级特征一并 pivot 成 _t00.._t95。

为什么需要 v2：
- 旧版 02_create_company_wide_table.py 会把 hour/minute/rolling/lag 等随 time_point 变化的列放进 pivot 的 index，
  导致生成的所谓“宽表”仍然是一日多行（甚至接近长表），并且容易出现你看到的 lag_1d 等历史遗留列。
- 这里的 v2 明确：index 只保留 (date, company, company_code, company_type)，其余需要保留的时点级特征全部 pivot。

默认 pivot 列（满足你提出的“气温特征 + D-5 滞后”）：
  - load, lag_5d, lag_6d, lag_7d, temperature

可通过 --pivot-cols 自定义更多列（必须在 company_features.parquet 中存在）。

输出：
  - 批次 parquet：processed/features_engineered/load/prediction_tables/company_batches_v2/...
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import argparse
from typing import List, Optional

import numpy as np
import pandas as pd
from loguru import logger
from src.utils.logger import setup_logger

import holidays


def _season_from_month(month: int) -> int:
    # 1=春,2=夏,3=秋,4=冬
    return (month % 12) // 3 + 1


def add_date_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    out = df.copy()
    d = pd.to_datetime(out[date_col])
    out["year"] = d.dt.year
    out["month"] = d.dt.month
    out["day"] = d.dt.day
    out["weekday"] = d.dt.dayofweek
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    out["day_of_year"] = d.dt.dayofyear
    out["week_of_year"] = d.dt.isocalendar().week.astype(int)
    out["season"] = out["month"].apply(_season_from_month).astype(int)

    china_holidays = holidays.China(years=range(int(out["year"].min()), int(out["year"].max()) + 1))
    out["is_holiday"] = d.dt.date.isin(china_holidays).astype(int)
    out["is_workday"] = ((out["is_weekend"] == 0) & (out["is_holiday"] == 0)).astype(int)
    return out


def pivot_one_column(
    df: pd.DataFrame,
    index_cols: List[str],
    time_col: str,
    value_col: str,
) -> pd.DataFrame:
    pivot_df = df.pivot_table(
        index=index_cols,
        columns=time_col,
        values=value_col,
        aggfunc="first",
    )

    # 确保 0..95
    pivot_df = pivot_df.reindex(columns=list(range(96)))
    pivot_df.columns = [f"{value_col}_t{int(c):02d}" for c in pivot_df.columns]
    return pivot_df.reset_index()


def create_company_wide_batches_v2(
    features_path: Path,
    output_dir: Path,
    companies_per_batch: int = 50,
    pivot_cols: Optional[List[str]] = None,
    index_cols: Optional[List[str]] = None,
) -> None:
    if pivot_cols is None:
        pivot_cols = ["load", "lag_5d", "lag_6d", "lag_7d", "temperature"]
    if index_cols is None:
        index_cols = ["date", "company", "company_code", "company_type"]

    logger.info(f"读取企业特征长表（仅必要列）: {features_path}")

    # 只读必要列，显著降低内存压力
    base_cols = list(dict.fromkeys(index_cols + ["time_point"] + pivot_cols))
    df = pd.read_parquet(features_path, columns=base_cols)
    logger.info(f"读取完成，形状: {df.shape}，列数: {len(df.columns)}")

    # 基础检查
    miss = [c for c in (index_cols + ["time_point"]) if c not in df.columns]
    if miss:
        raise ValueError(f"缺少必要列: {miss}")

    # 过滤掉不存在的 pivot 列（容错）
    pivot_cols_exist = [c for c in pivot_cols if c in df.columns]
    missing_pivot = [c for c in pivot_cols if c not in df.columns]
    if missing_pivot:
        logger.warning(f"以下 pivot 列在特征长表中不存在，将跳过: {missing_pivot}")
    if not pivot_cols_exist:
        raise ValueError("没有任何可 pivot 的列")

    companies = sorted(df["company"].dropna().astype(str).unique())
    n_batches = int(np.ceil(len(companies) / companies_per_batch))

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"企业数: {len(companies)}，每批 {companies_per_batch}，共 {n_batches} 批。输出目录: {output_dir}")

    for i in range(n_batches):
        start = i * companies_per_batch
        end = min((i + 1) * companies_per_batch, len(companies))
        batch_companies = set(companies[start:end])
        logger.info(f"处理批次 {i+1}/{n_batches}: companies {start+1}-{end}")

        batch_df = df[df["company"].astype(str).isin(batch_companies)].copy()
        logger.info(f"  该批长表记录数: {len(batch_df)}")

        # 逐列 pivot，再按 index 合并
        wide_parts = []
        for col in pivot_cols_exist:
            wide_col = pivot_one_column(batch_df, index_cols=index_cols, time_col="time_point", value_col=col)
            wide_parts.append(wide_col)
            logger.info(f"  pivot {col} 完成，形状: {wide_col.shape}")

        wide_df = wide_parts[0]
        for part in wide_parts[1:]:
            wide_df = wide_df.merge(part, on=index_cols, how="inner")

        # 追加 date 静态特征（避免 hour/minute/peak_valley_flat 这类 time_point 特征污染宽表）
        wide_df = add_date_features(wide_df, date_col="date")

        out_path = output_dir / f"company_wide_table_v2_batch_{i+1:03d}.parquet"
        wide_df.to_parquet(out_path, index=False)
        logger.info(f"  ✓ 已保存: {out_path} (shape={wide_df.shape})")

        del batch_df, wide_parts, wide_df


def main():
    setup_logger()

    parser = argparse.ArgumentParser(description="创建企业宽表 v2（date,company 级别 + 多列 pivot）")
    parser.add_argument(
        "--features-path",
        default="processed/features_engineered/load/company_features.parquet",
        help="企业特征长表 parquet",
    )
    parser.add_argument(
        "--output-dir",
        default="processed/features_engineered/load/prediction_tables/company_batches_v2",
        help="输出批次目录",
    )
    parser.add_argument("--companies-per-batch", type=int, default=50, help="每批企业数")
    parser.add_argument(
        "--pivot-cols",
        default="load,lag_5d,lag_6d,lag_7d,temperature",
        help="需要 pivot 的列，逗号分隔",
    )
    args = parser.parse_args()

    features_path = project_root / args.features_path
    output_dir = project_root / args.output_dir
    pivot_cols = [c.strip() for c in str(args.pivot_cols).split(",") if c.strip()]

    create_company_wide_batches_v2(
        features_path=features_path,
        output_dir=output_dir,
        companies_per_batch=int(args.companies_per_batch),
        pivot_cols=pivot_cols,
    )


if __name__ == "__main__":
    main()

