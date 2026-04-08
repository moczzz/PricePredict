#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试企业气温特征构建
"""
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from loguru import logger
from src.data import LoadDataLoader
from src.features import LoadFeatureEngineer

logger.add(project_root / "logs/load_predict.log", rotation="10 MB", level="INFO")

def test_company_temperature():
    """测试企业气温特征构建"""
    logger.info("=" * 60)
    logger.info("测试企业气温特征构建")
    logger.info("=" * 60)
    
    # 1. 加载数据
    logger.info("\n步骤1: 加载数据")
    
    # 加载企业特征数据
    features_df = pd.read_parquet(project_root / 'processed/features_engineered/load/company_features.parquet')
    logger.info(f"企业特征数据形状: {features_df.shape}")
    
    # 选择一家企业进行测试
    companies = features_df['company'].unique()
    test_company = companies[0]  # 选择第一家
    logger.info(f"\n选择测试企业: {test_company}")
    
    company_df = features_df[features_df['company'] == test_company].copy()
    logger.info(f"该企业数据量: {len(company_df)} 条记录")
    logger.info(f"时间范围: {company_df['datetime'].min()} 至 {company_df['datetime'].max()}")
    
    # 加载气温数据和匹配文件
    loader = LoadDataLoader()
    temperature_data = loader.load_temperature_data()
    company_mapping = loader.load_company_temperature_mapping()
    
    logger.info(f"\n气温数据形状: {temperature_data.shape}")
    logger.info(f"匹配文件形状: {company_mapping.shape}")
    logger.info(f"匹配文件列名: {list(company_mapping.columns)}")
    
    # 2. 测试匹配功能
    logger.info("\n步骤2: 测试企业名称匹配")
    engineer = LoadFeatureEngineer()
    
    # 测试匹配
    matched_name = engineer._match_company_name(test_company, company_mapping['企业名称'])
    if matched_name:
        temp_region = company_mapping[company_mapping['企业名称'] == matched_name]['匹配气温区域'].iloc[0]
        logger.info(f"  ✓ 匹配成功!")
        logger.info(f"  特征数据中的名称: {test_company}")
        logger.info(f"  匹配文件中的名称: {matched_name}")
        logger.info(f"  匹配的气温区域: {temp_region}")
        
        # 检查该区域是否有气温数据
        region_temp_data = temperature_data[temperature_data['address'] == temp_region]
        logger.info(f"  该区域的气温数据量: {len(region_temp_data)}")
        if len(region_temp_data) > 0:
            logger.info(f"  气温数据时间范围: {region_temp_data['datetime'].min()} 至 {region_temp_data['datetime'].max()}")
    else:
        logger.warning(f"  ✗ 匹配失败: {test_company}")
        return
    
    # 3. 构建气温特征
    logger.info("\n步骤3: 构建气温特征")
    
    # 只使用前100条记录进行测试（加快速度）
    test_df = company_df.head(100).copy()
    
    # 构建气温特征
    result_df = engineer.build_temperature_features(
        test_df,
        temperature_data,
        company_mapping
    )
    
    logger.info(f"\n构建后的数据形状: {result_df.shape}")
    logger.info(f"新增的列: {[col for col in result_df.columns if col not in test_df.columns]}")
    
    # 4. 检查气温特征
    logger.info("\n步骤4: 检查气温特征")
    temp_features = [col for col in result_df.columns if 'temp' in col.lower() or 'temperature' in col.lower()]
    
    if temp_features:
        logger.info(f"  找到 {len(temp_features)} 个气温相关特征:")
        for feat in temp_features:
            missing_rate = result_df[feat].isna().sum() / len(result_df)
            if pd.notna(result_df[feat]).any():
                min_val = result_df[feat].min()
                max_val = result_df[feat].max()
                mean_val = result_df[feat].mean()
                logger.info(f"    {feat}:")
                logger.info(f"      缺失率: {missing_rate:.2%}")
                logger.info(f"      范围: {min_val:.2f} - {max_val:.2f}")
                logger.info(f"      均值: {mean_val:.2f}")
            else:
                logger.warning(f"    {feat}: 全部为NaN")
        
        # 显示一些示例数据
        logger.info("\n  示例数据（前5条记录）:")
        sample_cols = ['datetime', 'company'] + temp_features[:3]  # 只显示前3个气温特征
        sample_cols = [col for col in sample_cols if col in result_df.columns]
        print(result_df[sample_cols].head(5).to_string())
    else:
        logger.warning("  未找到气温特征，可能匹配失败")
    
    # 5. 保存测试结果
    logger.info("\n步骤5: 保存测试结果")
    output_dir = project_root / 'outputs/metrics/load'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存测试结果
    test_result_path = output_dir / f'test_temperature_{test_company.replace("/", "_")}.csv'
    result_df.to_csv(test_result_path, index=False, encoding='utf-8-sig')
    logger.info(f"  测试结果已保存: {test_result_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info("测试完成")
    logger.info("=" * 60)
    
    return result_df

if __name__ == "__main__":
    test_company_temperature()
