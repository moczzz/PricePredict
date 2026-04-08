#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将企业聚类结果（company -> cluster_id）作为特征合并到企业宽表中。

支持两种输入：
  1) 单一宽表文件（parquet）: --wide-table
  2) 分批宽表目录（batch parquet）: --batch-dir

输出：
  - 单一宽表：保存为指定 --output
  - 分批宽表：保存到指定 --output-dir（保持原文件名）

另外支持将 `cluster_id` 与 `company_type` 合并为一个字段（减少重复特征）：
  - company_group = f"{company_type}_k{cluster_id}"
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import argparse
from typing import List, Optional

import pandas as pd
from loguru import logger
from tqdm import tqdm

from src.utils.logger import setup_logger


def _insert_column_after(df: pd.DataFrame, col: str, after: str) -> pd.DataFrame:
    """尽量把 col 放到 after 列之后（不改变其余列相对顺序）。"""
    if col not in df.columns or after not in df.columns:
        return df
    cols = list(df.columns)
    cols.remove(col)
    idx = cols.index(after) + 1
    cols.insert(idx, col)
    return df[cols]


def _load_mapping(mapping_path: Path) -> pd.DataFrame:
    mapping = pd.read_parquet(mapping_path)
    need_cols = {"company", "cluster_id"}
    miss = need_cols - set(mapping.columns)
    if miss:
        raise ValueError(f"聚类映射表缺少列: {sorted(miss)}，实际列: {list(mapping.columns)}")
    mapping = mapping[["company", "cluster_id"]].copy()
    mapping["company"] = mapping["company"].astype(str)
    return mapping


def add_cluster_to_wide_table_df(wide_df: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    if "company" not in wide_df.columns:
        raise ValueError("宽表中缺少 company 列，无法合并聚类结果")

    out = wide_df.copy()
    out["company"] = out["company"].astype(str)
    out = out.merge(mapping, on="company", how="left")

    n_missing = int(out["cluster_id"].isna().sum())
    if n_missing > 0:
        logger.warning(f"存在 {n_missing} 行未匹配到 cluster_id（将保留 NaN）")

    # 更友好的列顺序：放在 company 后面
    out = _insert_column_after(out, "cluster_id", after="company")
    return out


def _maybe_add_company_group(
    df: pd.DataFrame,
    add_company_group: bool,
    drop_company_type: bool,
    drop_cluster_id: bool,
) -> pd.DataFrame:
    if not add_company_group:
        return df
    if "company_type" not in df.columns or "cluster_id" not in df.columns:
        logger.warning("缺少 company_type 或 cluster_id，跳过 company_group 构造")
        return df

    out = df.copy()
    out["company_group"] = (
        out["company_type"].astype(str).fillna("NA") + "_k" + out["cluster_id"].astype("Int64").astype(str)
    )
    out = _insert_column_after(out, "company_group", after="company")

    if drop_company_type and "company_type" in out.columns:
        out = out.drop(columns=["company_type"])
    if drop_cluster_id and "cluster_id" in out.columns:
        out = out.drop(columns=["cluster_id"])

    return out


def process_single_wide_table(
    wide_table_path: Path,
    mapping: pd.DataFrame,
    output_path: Path,
    add_company_group: bool,
    drop_company_type: bool,
    drop_cluster_id: bool,
):
    logger.info(f"读取宽表: {wide_table_path}")
    wide_df = pd.read_parquet(wide_table_path)
    logger.info(f"宽表形状: {wide_df.shape}")

    out_df = add_cluster_to_wide_table_df(wide_df, mapping)
    out_df = _maybe_add_company_group(out_df, add_company_group, drop_company_type, drop_cluster_id)
    logger.info(f"合并后形状: {out_df.shape}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(output_path, index=False)
    logger.info(f"已保存: {output_path}")


def process_batch_dir(
    batch_dir: Path,
    mapping: pd.DataFrame,
    output_dir: Path,
    add_company_group: bool,
    drop_company_type: bool,
    drop_cluster_id: bool,
) -> List[Path]:
    # 兼容不同批次命名（v1/v2）
    batch_files = sorted(batch_dir.glob("company_wide_table_batch_*.parquet"))
    if not batch_files:
        batch_files = sorted(batch_dir.glob("company_wide_table_v2_batch_*.parquet"))
    if not batch_files:
        # 最后兜底：目录内所有 parquet
        batch_files = sorted(batch_dir.glob("*.parquet"))
    if not batch_files:
        raise FileNotFoundError(f"未在目录中找到批次文件: {batch_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    saved: List[Path] = []
    for f in tqdm(batch_files, desc="Adding cluster_id to batches"):
        df = pd.read_parquet(f)
        out_df = add_cluster_to_wide_table_df(df, mapping)
        out_df = _maybe_add_company_group(out_df, add_company_group, drop_company_type, drop_cluster_id)
        out_path = output_dir / f.name
        out_df.to_parquet(out_path, index=False)
        saved.append(out_path)

    logger.info(f"处理完成，输出目录: {output_dir}，文件数: {len(saved)}")
    return saved


def main():
    setup_logger()

    parser = argparse.ArgumentParser(description="将企业聚类结果合并到企业宽表")
    parser.add_argument(
        "--cluster-mapping",
        default="processed/features_engineered/load/company_cluster_mapping.parquet",
        help="聚类映射表 parquet（company, cluster_id）",
    )

    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--wide-table", default=None, help="单一企业宽表 parquet 路径")
    g.add_argument("--batch-dir", default=None, help="企业宽表批次目录（company_wide_table_batch_*.parquet）")

    parser.add_argument("--output", default=None, help="单一宽表输出 parquet（仅 --wide-table 时需要）")
    parser.add_argument("--output-dir", default=None, help="批次输出目录（仅 --batch-dir 时需要）")

    parser.add_argument(
        "--add-company-group",
        action="store_true",
        help="生成 company_group = company_type + '_k' + cluster_id",
    )
    parser.add_argument(
        "--drop-company-type",
        action="store_true",
        help="生成 company_group 后删除 company_type 列",
    )
    parser.add_argument(
        "--drop-cluster-id",
        action="store_true",
        help="生成 company_group 后删除 cluster_id 列（不推荐）",
    )

    args = parser.parse_args()

    mapping_path = project_root / args.cluster_mapping
    mapping = _load_mapping(mapping_path)
    logger.info(f"加载聚类映射: {mapping_path} (companies={mapping['company'].nunique()})")

    if args.wide_table:
        if not args.output:
            raise ValueError("使用 --wide-table 时必须提供 --output")
        wide_table_path = project_root / args.wide_table
        output_path = project_root / args.output
        process_single_wide_table(
            wide_table_path,
            mapping,
            output_path,
            add_company_group=bool(args.add_company_group),
            drop_company_type=bool(args.drop_company_type),
            drop_cluster_id=bool(args.drop_cluster_id),
        )
        return

    if args.batch_dir:
        if not args.output_dir:
            raise ValueError("使用 --batch-dir 时必须提供 --output-dir")
        batch_dir = project_root / args.batch_dir
        output_dir = project_root / args.output_dir
        process_batch_dir(
            batch_dir,
            mapping,
            output_dir,
            add_company_group=bool(args.add_company_group),
            drop_company_type=bool(args.drop_company_type),
            drop_cluster_id=bool(args.drop_cluster_id),
        )
        return


if __name__ == "__main__":
    main()

