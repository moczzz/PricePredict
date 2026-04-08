#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试气温匹配功能
"""
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from src.features.load_feature_engineer import LoadFeatureEngineer
from loguru import logger

logger.add(project_root / "logs/load_predict.log", rotation="10 MB", level="INFO")

def test_matching():
    """测试匹配功能"""
    logger.info("测试气温匹配功能")
    
    # 加载匹配文件
    mapping_df = pd.read_excel('企业气温数据匹配清单.xlsx')
    logger.info(f"匹配文件列名: {list(mapping_df.columns)}")
    logger.info(f"匹配文件数据量: {len(mapping_df)}")
    
    # 加载特征数据中的企业名称
    features_df = pd.read_parquet(project_root / 'processed/features_engineered/load/company_features.parquet')
    companies = features_df['company'].unique()[:50]
    logger.info(f"特征数据中的企业数量（前50个）: {len(companies)}")
    
    # 创建特征工程器
    engineer = LoadFeatureEngineer()
    
    # 测试去除前缀功能
    logger.info("\n测试去除前缀功能:")
    test_names = [
        'A028广州港集团有限公司',
        'AC16广东建工工业设备安装有限公司',
        '佛山印染纺织（顺德）有限公司'
    ]
    for name in test_names:
        cleaned = engineer._remove_company_prefix(name)
        logger.info(f"  {name} -> {cleaned}")
    
    # 测试匹配功能
    logger.info("\n测试企业名称匹配:")
    matched = 0
    unmatched = []
    
    for company in companies[:20]:
        matched_name = engineer._match_company_name(company, mapping_df['企业名称'])
        if matched_name:
            matched += 1
            temp_region = mapping_df[mapping_df['企业名称'] == matched_name]['匹配气温区域'].iloc[0]
            logger.info(f"  ✓ {company} -> {matched_name} -> {temp_region}")
        else:
            unmatched.append(company)
            logger.warning(f"  ✗ {company} -> 未匹配")
    
    logger.info(f"\n匹配统计: {matched}/20 个企业成功匹配")
    if unmatched:
        logger.warning(f"未匹配的企业: {unmatched[:10]}")

if __name__ == "__main__":
    test_matching()
