#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
分批创建企业数据宽表
由于企业数据量很大，使用分批处理避免内存溢出
"""
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from loguru import logger
from src.utils.logger import setup_logger

# 设置日志
setup_logger()


def create_wide_table_batch(df: pd.DataFrame,
                           target_column: str,
                           id_columns: List[str],
                           time_column: str = 'time_point') -> pd.DataFrame:
    """
    创建宽表（将时间点从行转换为列）
    
    Args:
        df: 长格式数据
        target_column: 目标列名
        id_columns: 标识列（如日期、企业等）
        time_column: 时间点列（0-95）
        
    Returns:
        宽表DataFrame，列包括id_columns + target_column_t00, target_column_t01, ..., target_column_t95
    """
    logger.info(f"创建宽表，目标列: {target_column}, ID列: {id_columns}")
    
    # 确保时间点列存在且为数值类型
    if time_column not in df.columns:
        raise ValueError(f"时间点列 {time_column} 不存在")
    
    # 获取其他列（非id列、非时间列、非目标列）
    other_columns = [col for col in df.columns 
                    if col not in id_columns + [time_column, target_column, 'datetime']]
    
    # 创建宽表
    pivot_df = df.pivot_table(
        index=id_columns + other_columns,
        columns=time_column,
        values=target_column,
        aggfunc='first'
    ).reset_index()
    
    # 重命名列
    new_columns = id_columns + other_columns
    time_columns = []
    
    # 处理pivot后的列名
    if isinstance(pivot_df.columns, pd.MultiIndex):
        for col in pivot_df.columns:
            if col[0] in new_columns:
                time_columns.append(col[0])
            elif isinstance(col[1], (int, float)) and 0 <= col[1] < 96:
                time_columns.append(f'{target_column}_t{int(col[1]):02d}')
            else:
                time_columns.append(str(col[1]) if col[1] not in new_columns else col[0])
    else:
        for col in pivot_df.columns:
            if col in new_columns:
                time_columns.append(col)
            elif str(col).isdigit() and 0 <= int(col) < 96:
                time_columns.append(f'{target_column}_t{int(col):02d}')
            else:
                time_columns.append(str(col))
    
    pivot_df.columns = time_columns
    
    logger.info(f"宽表创建完成，形状: {pivot_df.shape}")
    return pivot_df


def create_company_wide_table_batch(features_path: str,
                                   output_dir: str,
                                   batch_size: int = 50,
                                   companies_per_batch: Optional[int] = None):
    """
    分批创建企业数据宽表
    
    Args:
        features_path: 特征数据文件路径
        output_dir: 输出目录
        batch_size: 每批处理的日期数量（按日期分组）
        companies_per_batch: 每批处理的企业数量（如果指定，则按企业分组）
    """
    logger.info("=" * 60)
    logger.info("分批创建企业数据宽表")
    logger.info("=" * 60)
    
    # 1. 加载特征数据
    logger.info("\n步骤1: 加载特征数据")
    logger.info(f"加载文件: {features_path}")
    df = pd.read_parquet(features_path)
    logger.info(f"数据形状: {df.shape}")
    logger.info(f"企业数量: {df['company'].nunique() if 'company' in df.columns else 'N/A'}")
    logger.info(f"日期数量: {df['date'].nunique() if 'date' in df.columns else 'N/A'}")
    
    # 2. 确定分批策略
    if companies_per_batch:
        # 按企业分批
        logger.info(f"\n分批策略: 按企业分批，每批 {companies_per_batch} 个企业")
        companies = sorted(df['company'].unique())
        n_batches = (len(companies) + companies_per_batch - 1) // companies_per_batch
        
        for i in range(n_batches):
            start_idx = i * companies_per_batch
            end_idx = min((i + 1) * companies_per_batch, len(companies))
            batch_companies = companies[start_idx:end_idx]
            
            logger.info(f"\n处理批次 {i+1}/{n_batches}: 企业 {start_idx+1}-{end_idx} ({len(batch_companies)} 个企业)")
            
            # 筛选该批企业的数据
            batch_df = df[df['company'].isin(batch_companies)].copy()
            logger.info(f"  该批数据量: {len(batch_df)} 条记录")
            
            # 创建宽表
            try:
                wide_df = create_wide_table_batch(
                    batch_df,
                    target_column='load',
                    id_columns=['date', 'company'],
                    time_column='time_point'
                )
                
                # 保存宽表
                output_path = Path(output_dir) / f'company_wide_table_batch_{i+1:03d}.parquet'
                wide_df.to_parquet(output_path, index=False)
                logger.info(f"  ✓ 宽表已保存: {output_path} (形状: {wide_df.shape})")
                
            except Exception as e:
                logger.error(f"  ✗ 批次 {i+1} 处理失败: {e}")
                continue
            
            # 释放内存
            del batch_df, wide_df
    
    else:
        # 按日期分批
        logger.info(f"\n分批策略: 按日期分批，每批 {batch_size} 个日期")
        dates = sorted(df['date'].unique())
        n_batches = (len(dates) + batch_size - 1) // batch_size
        
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(dates))
            batch_dates = dates[start_idx:end_idx]
            
            logger.info(f"\n处理批次 {i+1}/{n_batches}: 日期 {batch_dates[0]} 至 {batch_dates[-1]} ({len(batch_dates)} 个日期)")
            
            # 筛选该批日期的数据
            batch_df = df[df['date'].isin(batch_dates)].copy()
            logger.info(f"  该批数据量: {len(batch_df)} 条记录")
            
            # 创建宽表
            try:
                wide_df = create_wide_table_batch(
                    batch_df,
                    target_column='load',
                    id_columns=['date', 'company'],
                    time_column='time_point'
                )
                
                # 保存宽表
                output_path = Path(output_dir) / f'company_wide_table_batch_{i+1:03d}.parquet'
                wide_df.to_parquet(output_path, index=False)
                logger.info(f"  ✓ 宽表已保存: {output_path} (形状: {wide_df.shape})")
                
            except Exception as e:
                logger.error(f"  ✗ 批次 {i+1} 处理失败: {e}")
                continue
            
            # 释放内存
            del batch_df, wide_df
    
    logger.info("\n" + "=" * 60)
    logger.info("分批处理完成")
    logger.info("=" * 60)
    logger.info(f"所有批次文件已保存到: {output_dir}")
    logger.info(f"共生成 {n_batches} 个批次文件")


def merge_wide_table_batches(batch_dir: str,
                             output_path: str,
                             max_batches: Optional[int] = None):
    """
    合并分批生成的宽表（可选，如果内存允许）
    
    Args:
        batch_dir: 批次文件目录
        output_path: 合并后的输出文件路径
        max_batches: 最多合并的批次数量（如果指定，只合并前N个批次）
    """
    logger.info("=" * 60)
    logger.info("合并宽表批次")
    logger.info("=" * 60)
    
    batch_dir = Path(batch_dir)
    batch_files = sorted(batch_dir.glob('company_wide_table_batch_*.parquet'))
    
    if max_batches:
        batch_files = batch_files[:max_batches]
    
    logger.info(f"找到 {len(batch_files)} 个批次文件")
    
    if len(batch_files) == 0:
        logger.warning("未找到批次文件")
        return
    
    # 分批合并（避免一次性加载所有文件）
    merged_dfs = []
    batch_size = 10  # 每次合并10个批次
    
    for i in range(0, len(batch_files), batch_size):
        batch_group = batch_files[i:i+batch_size]
        logger.info(f"合并批次 {i+1}-{min(i+batch_size, len(batch_files))}/{len(batch_files)}")
        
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
            # 合并这一组
            merged_group = pd.concat(group_dfs, ignore_index=True)
            merged_dfs.append(merged_group)
            logger.info(f"  该组合并完成，形状: {merged_group.shape}")
            del group_dfs, merged_group
    
    # 最终合并
    if merged_dfs:
        logger.info("\n最终合并所有批次...")
        final_df = pd.concat(merged_dfs, ignore_index=True)
        logger.info(f"最终数据形状: {final_df.shape}")
        
        # 保存
        final_df.to_parquet(output_path, index=False)
        logger.info(f"合并后的宽表已保存: {output_path}")
        
        del final_df
    
    logger.info("\n" + "=" * 60)
    logger.info("合并完成")
    logger.info("=" * 60)


def main():
    """主函数"""
    # 配置
    features_path = 'processed/features_engineered/load/company_features.parquet'
    output_dir = 'processed/features_engineered/load/prediction_tables/company_batches'
    
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 分批创建宽表
    # 策略1: 按企业分批（推荐，每批50个企业）
    create_company_wide_table_batch(
        features_path=features_path,
        output_dir=output_dir,
        companies_per_batch=50  # 每批处理50个企业
    )
    
    # 可选: 合并批次（如果内存允许，可以尝试合并部分批次）
    # merge_wide_table_batches(
    #     batch_dir=output_dir,
    #     output_path='processed/features_engineered/load/prediction_tables/company_unified_prediction_table.parquet',
    #     max_batches=10  # 只合并前10个批次作为示例
    # )


if __name__ == "__main__":
    main()
