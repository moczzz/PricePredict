#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查数据划分的具体日期

查看各模型训练时使用的训练集和验证集的时间范围。
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from loguru import logger
from src.utils.logger import setup_logger


def check_market_data_split():
    """检查市场数据的划分日期"""
    logger.info("=" * 60)
    logger.info("市场数据时间划分检查")
    logger.info("=" * 60)
    
    market_path = project_root / "processed/features_engineered/load/market_features.parquet"
    if not market_path.exists():
        logger.error(f"文件不存在: {market_path}")
        return
    
    df = pd.read_parquet(market_path)
    df = df.sort_values("datetime")
    
    total_samples = len(df)
    n_train = int(total_samples * 0.8)
    n_val = total_samples - n_train
    
    train_end_idx = n_train - 1
    val_start_idx = n_train
    
    train_end_date = df.iloc[train_end_idx]["datetime"]
    val_start_date = df.iloc[val_start_idx]["datetime"]
    
    logger.info(f"数据时间范围:")
    logger.info(f"  最早: {df['datetime'].min()}")
    logger.info(f"  最晚: {df['datetime'].max()}")
    logger.info(f"  总样本数: {total_samples:,}")
    logger.info(f"")
    logger.info(f"数据划分 (80% / 20%):")
    logger.info(f"  训练集: {n_train:,} 条样本")
    logger.info(f"    时间范围: {df['datetime'].min()} ~ {train_end_date}")
    logger.info(f"    截止日期: {train_end_date}")
    logger.info(f"  验证集: {n_val:,} 条样本")
    logger.info(f"    时间范围: {val_start_date} ~ {df['datetime'].max()}")
    logger.info(f"    开始日期: {val_start_date}")
    logger.info(f"")
    logger.info(f"划分界限: {train_end_date} / {val_start_date}")
    
    return {
        "total_samples": total_samples,
        "train_samples": n_train,
        "val_samples": n_val,
        "train_start": df['datetime'].min(),
        "train_end": train_end_date,
        "val_start": val_start_date,
        "val_end": df['datetime'].max(),
    }


def check_company_data_split():
    """检查企业数据的划分日期"""
    logger.info("=" * 60)
    logger.info("企业数据时间划分检查")
    logger.info("=" * 60)
    
    company_path = project_root / "processed/features_engineered/load/company_features.parquet"
    if not company_path.exists():
        logger.error(f"文件不存在: {company_path}")
        return
    
    df = pd.read_parquet(company_path)
    df = df.sort_values("datetime")
    
    total_samples = len(df)
    n_train = int(total_samples * 0.8)
    n_val = total_samples - n_train
    
    train_end_idx = n_train - 1
    val_start_idx = n_train
    
    train_end_date = df.iloc[train_end_idx]["datetime"]
    val_start_date = df.iloc[val_start_idx]["datetime"]
    
    logger.info(f"数据时间范围:")
    logger.info(f"  最早: {df['datetime'].min()}")
    logger.info(f"  最晚: {df['datetime'].max()}")
    logger.info(f"  总样本数: {total_samples:,}")
    logger.info(f"")
    logger.info(f"数据划分 (80% / 20%):")
    logger.info(f"  训练集: {n_train:,} 条样本")
    logger.info(f"    时间范围: {df['datetime'].min()} ~ {train_end_date}")
    logger.info(f"    截止日期: {train_end_date}")
    logger.info(f"  验证集: {n_val:,} 条样本")
    logger.info(f"    时间范围: {val_start_date} ~ {df['datetime'].max()}")
    logger.info(f"    开始日期: {val_start_date}")
    logger.info(f"")
    logger.info(f"划分界限: {train_end_date} / {val_start_date}")
    
    return {
        "total_samples": total_samples,
        "train_samples": n_train,
        "val_samples": n_val,
        "train_start": df['datetime'].min(),
        "train_end": train_end_date,
        "val_start": val_start_date,
        "val_end": df['datetime'].max(),
    }


def check_unified_model_split():
    """检查统一模型的数据划分（考虑max_samples限制）"""
    logger.info("=" * 60)
    logger.info("统一模型数据时间划分检查（考虑max_samples=2,000,000）")
    logger.info("=" * 60)
    
    market_path = project_root / "processed/features_engineered/load/market_features.parquet"
    company_path = project_root / "processed/features_engineered/load/company_features.parquet"
    
    if not market_path.exists() or not company_path.exists():
        logger.error("数据文件不存在")
        return
    
    # 加载数据
    market_df = pd.read_parquet(market_path)
    company_df = pd.read_parquet(company_path)
    
    # 标记来源
    market_df["is_market"] = 1
    company_df["is_market"] = 0
    
    # 合并
    df_all = pd.concat([market_df, company_df], ignore_index=True)
    df_all["datetime"] = pd.to_datetime(df_all["datetime"])
    
    # 按时间排序
    df_all = df_all.sort_values("datetime")
    
    # 模拟统一模型的采样逻辑（max_samples=2,000,000）
    max_samples = 2_000_000
    if len(df_all) > max_samples:
        logger.info(f"原始数据: {len(df_all):,} 条")
        logger.info(f"随机采样到: {max_samples:,} 条（random_state=42）")
        df_all = df_all.sample(n=max_samples, random_state=42)
        df_all = df_all.sort_values("datetime")
        logger.info(f"采样后数据: {len(df_all):,} 条")
    
    total_samples = len(df_all)
    n_train = int(total_samples * 0.8)
    n_val = total_samples - n_train
    
    train_end_idx = n_train - 1
    val_start_idx = n_train
    
    train_end_date = df_all.iloc[train_end_idx]["datetime"]
    val_start_date = df_all.iloc[val_start_idx]["datetime"]
    
    logger.info(f"")
    logger.info(f"数据时间范围:")
    logger.info(f"  最早: {df_all['datetime'].min()}")
    logger.info(f"  最晚: {df_all['datetime'].max()}")
    logger.info(f"  总样本数: {total_samples:,}")
    logger.info(f"")
    logger.info(f"数据划分 (80% / 20%):")
    logger.info(f"  训练集: {n_train:,} 条样本")
    logger.info(f"    时间范围: {df_all['datetime'].min()} ~ {train_end_date}")
    logger.info(f"    截止日期: {train_end_date}")
    logger.info(f"  验证集: {n_val:,} 条样本")
    logger.info(f"    时间范围: {val_start_date} ~ {df_all['datetime'].max()}")
    logger.info(f"    开始日期: {val_start_date}")
    logger.info(f"")
    logger.info(f"划分界限: {train_end_date} / {val_start_date}")
    
    # 统计市场和企业样本的分布
    train_df = df_all.iloc[:n_train]
    val_df = df_all.iloc[n_train:]
    
    logger.info(f"")
    logger.info(f"训练集中:")
    logger.info(f"  市场样本: {len(train_df[train_df['is_market']==1]):,} 条")
    logger.info(f"  企业样本: {len(train_df[train_df['is_market']==0]):,} 条")
    logger.info(f"验证集中:")
    logger.info(f"  市场样本: {len(val_df[val_df['is_market']==1]):,} 条")
    logger.info(f"  企业样本: {len(val_df[val_df['is_market']==0]):,} 条")
    
    return {
        "total_samples": total_samples,
        "train_samples": n_train,
        "val_samples": n_val,
        "train_start": df_all['datetime'].min(),
        "train_end": train_end_date,
        "val_start": val_start_date,
        "val_end": df_all['datetime'].max(),
    }


def main():
    """主函数"""
    setup_logger()
    
    # 检查市场数据
    market_info = check_market_data_split()
    
    logger.info("")
    logger.info("")
    
    # 检查企业数据
    company_info = check_company_data_split()
    
    logger.info("")
    logger.info("")
    
    # 检查统一模型
    unified_info = check_unified_model_split()
    
    # 保存结果
    output_dir = project_root / "outputs" / "metrics" / "load"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    summary = {
        "市场独立模型": market_info,
        "企业独立模型": company_info,
        "统一模型": unified_info,
    }
    
    # 保存为CSV
    summary_df = pd.DataFrame(summary).T
    summary_path = output_dir / "data_split_dates_summary.csv"
    summary_df.to_csv(summary_path, encoding="utf-8-sig")
    logger.info("")
    logger.info(f"划分日期汇总已保存: {summary_path}")
    
    logger.info("")
    logger.info("=" * 60)
    logger.info("数据划分日期检查完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
