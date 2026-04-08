#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
合并企业宽表批次（可选）
如果内存允许，可以合并部分或全部批次文件
"""
import sys
from pathlib import Path
from typing import Optional
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import argparse
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from src.utils.logger import setup_logger

# 设置日志
setup_logger()


def merge_wide_table_batches(batch_dir: str,
                             output_path: str,
                             max_batches: Optional[int] = None,
                             batch_merge_size: int = 5,
                             streaming: bool = True):
    """
    合并分批生成的宽表
    
    Args:
        batch_dir: 批次文件目录
        output_path: 合并后的输出文件路径
        max_batches: 最多合并的批次数量（如果指定，只合并前N个批次）
        batch_merge_size: 每次合并的批次数量（避免一次性加载太多）
        streaming: 是否采用流式写入（推荐 True，避免内存溢出）
    """
    logger.info("=" * 60)
    logger.info("合并宽表批次")
    logger.info("=" * 60)
    
    batch_dir = Path(batch_dir)
    # 兼容不同批次命名（v1/v2）
    batch_files = sorted(batch_dir.glob('company_wide_table_batch_*.parquet'))
    if not batch_files:
        batch_files = sorted(batch_dir.glob('company_wide_table_v2_batch_*.parquet'))
    if not batch_files:
        batch_files = sorted(batch_dir.glob('*.parquet'))
    
    if max_batches:
        batch_files = batch_files[:max_batches]
    
    logger.info(f"找到 {len(batch_files)} 个批次文件")
    
    if len(batch_files) == 0:
        logger.warning("未找到批次文件")
        return
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if streaming:
        logger.info("使用流式写入方式合并（避免一次性占用大量内存）")
        writer: Optional[pq.ParquetWriter] = None
        total_rows = 0

        try:
            for i, batch_file in enumerate(batch_files, start=1):
                try:
                    df = pd.read_parquet(batch_file)
                    logger.info(f"  加载: {batch_file.name} (形状: {df.shape})")
                except Exception as e:
                    logger.error(f"  加载失败 {batch_file.name}: {e}")
                    continue

                table = pa.Table.from_pandas(df, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(output_path, table.schema, compression="snappy")
                writer.write_table(table)
                total_rows += df.shape[0]
                del df, table

                if i % 1 == 0:
                    logger.info(f"  已写入 {i}/{len(batch_files)} 个文件，累计行数: {total_rows}")
        finally:
            if writer is not None:
                writer.close()

        logger.info(f"合并后的宽表已保存: {output_path} (rows={total_rows})")
    else:
        # 分批合并（避免一次性加载所有文件），但最终仍会拼成一个大 DataFrame
        merged_dfs = []

        for i in range(0, len(batch_files), batch_merge_size):
            batch_group = batch_files[i:i+batch_merge_size]
            logger.info(f"合并批次 {i+1}-{min(i+batch_merge_size, len(batch_files))}/{len(batch_files)}")

            group_dfs = []
            for batch_file in batch_group:
                try:
                    df = pd.read_parquet(batch_file)
                    group_dfs.append(df)
                    logger.info(f"  加载: {batch_file.name} (形状: {df.shape})")
                except Exception as e:
                    logger.error(f"  加载失败 {batch_file.name}: {e}")
                    continue

            if group_dfs:
                merged_group = pd.concat(group_dfs, ignore_index=True)
                merged_dfs.append(merged_group)
                logger.info(f"  该组合并完成，形状: {merged_group.shape}")
                del group_dfs, merged_group

        if merged_dfs:
            logger.info("\n最终合并所有批次...")
            final_df = pd.concat(merged_dfs, ignore_index=True)
            logger.info(f"最终数据形状: {final_df.shape}")
            final_df.to_parquet(output_path, index=False)
            logger.info(f"合并后的宽表已保存: {output_path}")
            del final_df, merged_dfs
    
    logger.info("\n" + "=" * 60)
    logger.info("合并完成")
    logger.info("=" * 60)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="合并企业宽表批次文件")
    parser.add_argument(
        "--batch-dir",
        default="processed/features_engineered/load/prediction_tables/company_batches",
        help="批次文件目录（company_wide_table_batch_*.parquet）",
    )
    parser.add_argument(
        "--output-path",
        default="processed/features_engineered/load/prediction_tables/company_unified_prediction_table.parquet",
        help="合并后的输出 parquet 路径",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="最多合并前 N 个批次（默认合并全部）",
    )
    parser.add_argument(
        "--batch-merge-size",
        type=int,
        default=5,
        help="每次合并的批次数量（避免一次性加载太多）",
    )
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="禁用流式写入（不推荐，可能导致内存溢出）",
    )
    args = parser.parse_args()

    merge_wide_table_batches(
        batch_dir=args.batch_dir,
        output_path=args.output_path,
        max_batches=args.max_batches,
        batch_merge_size=int(args.batch_merge_size),
        streaming=(not args.no_streaming),
    )


if __name__ == "__main__":
    main()
