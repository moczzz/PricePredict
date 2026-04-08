#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
负荷特征工程主脚本
负责构建各类特征并生成用于预测的宽表
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import yaml
from typing import Dict, List, Optional
from loguru import logger
from src.data import LoadDataLoader
from src.features import LoadFeatureAnalyzer, LoadFeatureEngineer
from src.utils.config import load_config
from src.utils.logger import setup_logger

# 设置日志
setup_logger()


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("负荷特征工程开始")
    logger.info("=" * 60)
    
    # 1. 加载配置
    config_path = project_root / 'configs' / 'features' / 'load_features_config.yaml'
    config = load_config(config_path)
    
    # 2. 加载数据
    logger.info("\n步骤1: 加载处理后的数据")
    data_dir = Path(config.get('data_dir', 'processed/load_data'))
    
    # 加载清洗后的数据
    market_load = pd.read_parquet(data_dir / 'market_load_cleaned.parquet')
    company_load = pd.read_parquet(data_dir / 'company_load_cleaned.parquet')
    
    # 加载外部数据
    loader = LoadDataLoader(config.get('loader', {}))
    temperature_data = loader.load_temperature_data()
    company_mapping = loader.load_company_temperature_mapping()
    company_info = loader.load_company_info()
    
    # 3. 特征分析
    logger.info("\n步骤2: 特征分析")
    analyzer = LoadFeatureAnalyzer(config.get('analyzer', {}))
    
    # 分析全市场数据
    market_stats = analyzer.analyze_basic_statistics(market_load, target_column='load')
    market_temporal = analyzer.analyze_temporal_patterns(market_load, target_column='load')
    
    # 分析企业数据
    company_stats = analyzer.analyze_company_patterns(company_load, target_column='load')
    
    # 保存分析结果
    analysis_output_dir = Path(config.get('analysis_output_dir', 'outputs/metrics/load'))
    analysis_output_dir.mkdir(parents=True, exist_ok=True)
    
    pd.DataFrame([market_stats]).to_csv(analysis_output_dir / 'market_statistics.csv', index=False)
    market_temporal['hourly'].to_csv(analysis_output_dir / 'market_hourly_patterns.csv', index=False)
    company_stats.to_csv(analysis_output_dir / 'company_statistics.csv', index=False)
    
    # 4. 特征工程
    logger.info("\n步骤3: 构建特征")
    engineer = LoadFeatureEngineer(config.get('engineer', {}))
    
    # 为全市场数据构建特征
    logger.info("构建全市场特征")
    # 全市场数据：只构建时间特征、滞后特征、滚动特征
    market_features = engineer.build_time_features(market_load)
    market_features = engineer.build_lag_features(market_features, target_column='load', group_columns=None)
    market_features = engineer.build_rolling_features(market_features, target_column='load', group_columns=None)
    
    # 全市场也可以使用气温特征（使用默认区域或主要区域）
    if not temperature_data.empty and not company_mapping.empty:
        try:
            market_features = engineer.build_temperature_features(
                market_features,
                temperature_data,
                company_mapping
            )
        except Exception as e:
            logger.warning(f"全市场气温特征构建失败: {e}")
    
    # 为企业数据构建特征
    logger.info("构建企业特征")
    # 企业数据：构建所有特征
    company_features = engineer.build_all_features(
        company_load,
        target_column='load',
        group_columns=['company'],  # 按企业分组
        temperature_data=temperature_data,
        company_mapping=company_mapping,
        company_info=company_info
    )
    
    # 5. 生成用于预测的宽表（可选，大数据集可能内存不足）
    logger.info("\n步骤4: 生成预测宽表")
    
    # 全市场预测宽表（数据量小，可以直接创建）
    try:
        market_prediction_table = create_prediction_wide_table(
            market_features,
            target_column='load',
            id_columns=['date']
        )
        save_market_wide = True
    except Exception as e:
        logger.warning(f"全市场宽表创建失败: {e}，将跳过")
        market_prediction_table = None
        save_market_wide = False
    
    # 企业预测宽表（数据量很大，可能内存不足，先跳过）
    logger.info("企业数据量较大，宽表创建可能内存不足，将跳过企业宽表创建")
    logger.info("特征数据已保存，可在需要时使用LoadDataProcessor.create_wide_table()创建宽表")
    company_unified_table = None
    company_classified_tables = {}
    
    # 6. 保存特征和宽表
    logger.info("\n步骤5: 保存特征和宽表")
    features_output_dir = Path(config.get('features_output_dir', 'processed/features_engineered/load'))
    features_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存特征数据
    market_features.to_parquet(features_output_dir / 'market_features.parquet')
    company_features.to_parquet(features_output_dir / 'company_features.parquet')
    
    # 保存预测宽表（如果创建成功）
    prediction_output_dir = features_output_dir / 'prediction_tables'
    prediction_output_dir.mkdir(parents=True, exist_ok=True)
    
    if save_market_wide and market_prediction_table is not None:
        market_prediction_table.to_parquet(prediction_output_dir / 'market_prediction_table.parquet', index=False)
        logger.info(f"全市场预测宽表已保存: {prediction_output_dir / 'market_prediction_table.parquet'}")
    
    if company_unified_table is not None:
        company_unified_table.to_parquet(prediction_output_dir / 'company_unified_prediction_table.parquet', index=False)
        logger.info(f"企业统一预测宽表已保存")
    
    # 保存分类后的预测宽表
    if company_classified_tables:
        for category, table in company_classified_tables.items():
            table.to_parquet(prediction_output_dir / f'company_category_{category}_prediction_table.parquet', index=False)
            logger.info(f"企业分类预测宽表已保存: {category}")
    
    logger.info("\n" + "=" * 60)
    logger.info("负荷特征工程完成")
    logger.info("=" * 60)
    logger.info(f"特征输出目录: {features_output_dir}")
    logger.info(f"预测宽表输出目录: {prediction_output_dir}")


def create_prediction_wide_table(df: pd.DataFrame,
                                 target_column: str,
                                 id_columns: List[str],
                                 batch_size: int = 10000) -> pd.DataFrame:
    """
    创建用于预测的宽表
    
    Args:
        df: 特征数据DataFrame
        target_column: 目标列名
        id_columns: 标识列
        batch_size: 批处理大小（用于大数据集）
        
    Returns:
        预测宽表DataFrame
    """
    logger.info(f"创建预测宽表，目标列: {target_column}, ID列: {id_columns}")
    
    # 将96个时段的负荷值转换为列
    if 'time_point' in df.columns:
        # 获取非ID、非时间、非目标列的其他列
        other_columns = [col for col in df.columns 
                        if col not in id_columns + ['time_point', target_column, 'datetime']]
        
        # 对于大数据集，使用批处理
        if len(df) > batch_size:
            logger.info(f"数据量较大 ({len(df)} 条)，使用批处理方式创建宽表")
            wide_dfs = []
            
            # 按ID列分组处理
            if len(id_columns) > 0:
                unique_ids = df[id_columns].drop_duplicates()
                n_batches = (len(unique_ids) + batch_size - 1) // batch_size
                
                for i in range(n_batches):
                    start_idx = i * batch_size
                    end_idx = min((i + 1) * batch_size, len(unique_ids))
                    batch_ids = unique_ids.iloc[start_idx:end_idx]
                    
                    # 合并获取对应的数据
                    batch_df = df.merge(batch_ids, on=id_columns, how='inner')
                    
                    # 创建宽表
                    pivot_df = batch_df.pivot_table(
                        index=id_columns + other_columns,
                        columns='time_point',
                        values=target_column,
                        aggfunc='first'
                    ).reset_index()
                    
                    # 重命名列
                    new_columns = []
                    for col in pivot_df.columns:
                        if isinstance(col, tuple):
                            if col[1] in range(96):
                                new_columns.append(f'{target_column}_t{int(col[1]):02d}')
                            else:
                                new_columns.append(col[0] if col[0] not in id_columns + other_columns else str(col))
                        elif str(col).isdigit() and int(col) in range(96):
                            new_columns.append(f'{target_column}_t{int(col):02d}')
                        else:
                            new_columns.append(str(col))
                    
                    pivot_df.columns = new_columns
                    wide_dfs.append(pivot_df)
                    
                    logger.info(f"批处理进度: {i+1}/{n_batches}")
                
                wide_df = pd.concat(wide_dfs, ignore_index=True)
            else:
                # 如果没有ID列，直接分批处理
                wide_dfs = []
                for i in range(0, len(df), batch_size):
                    batch_df = df.iloc[i:i+batch_size]
                    pivot_df = batch_df.pivot_table(
                        index=other_columns,
                        columns='time_point',
                        values=target_column,
                        aggfunc='first'
                    ).reset_index()
                    wide_dfs.append(pivot_df)
                wide_df = pd.concat(wide_dfs, ignore_index=True)
        else:
            # 小数据集直接处理
            pivot_df = df.pivot_table(
                index=id_columns + other_columns,
                columns='time_point',
                values=target_column,
                aggfunc='first'
            ).reset_index()
            
            # 重命名列
            new_columns = []
            for col in pivot_df.columns:
                if isinstance(col, tuple):
                    if col[1] in range(96):
                        new_columns.append(f'{target_column}_t{int(col[1]):02d}')
                    else:
                        new_columns.append(col[0] if col[0] not in id_columns + other_columns else str(col))
                elif str(col).isdigit() and int(col) in range(96):
                    new_columns.append(f'{target_column}_t{int(col):02d}')
                else:
                    new_columns.append(str(col))
            
            pivot_df.columns = new_columns
            wide_df = pivot_df
    else:
        # 如果已经是宽表格式，直接返回
        logger.info("数据已经是宽表格式，直接返回")
        wide_df = df.copy()
    
    logger.info(f"宽表创建完成，形状: {wide_df.shape}")
    return wide_df


def create_classified_prediction_tables(df: pd.DataFrame,
                                       target_column: str,
                                       company_info: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    """
    创建按企业分类的预测宽表
    
    Args:
        df: 企业特征数据DataFrame
        target_column: 目标列名
        company_info: 企业信息DataFrame（可选，如果df中已有company_type则不需要）
    
    Returns:
        字典，key为企业类型，value为该类型的预测宽表
    """
    tables = {}
    
    # 检查是否有企业类型列
    if 'company_type' in df.columns:
        unique_types = df['company_type'].dropna().unique()
        logger.info(f"发现 {len(unique_types)} 个企业类型: {unique_types}")
        
        for company_type in unique_types:
            type_df = df[df['company_type'] == company_type].copy()
            if len(type_df) > 0:
                logger.info(f"处理企业类型 '{company_type}'，记录数: {len(type_df)}")
                tables[str(company_type)] = create_prediction_wide_table(
                    type_df,
                    target_column=target_column,
                    id_columns=['date', 'company']
                )
    else:
        logger.warning("数据中缺少company_type列，无法创建分类预测宽表")
    
    return tables


if __name__ == "__main__":
    main()
