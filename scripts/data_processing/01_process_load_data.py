#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
负荷数据处理主脚本
负责加载、清洗、处理负荷数据
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import yaml
from loguru import logger
from src.data import LoadDataLoader, LoadDataProcessor
from src.utils.config import load_config
from src.utils.logger import setup_logger

# 设置日志
setup_logger()


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("负荷数据处理开始")
    logger.info("=" * 60)
    
    # 1. 加载配置
    config_path = project_root / 'configs' / 'data' / 'load_data_config.yaml'
    config = load_config(config_path)
    
    # 2. 初始化加载器和处理器
    loader = LoadDataLoader(config.get('loader', {}))
    processor = LoadDataProcessor(config.get('processor', {}))
    
    # 3. 加载全市场负荷数据
    logger.info("\n步骤1: 加载全市场负荷数据")
    market_load_data = loader.load_market_load_data()
    
    # 4. 加载企业负荷数据
    logger.info("\n步骤2: 加载企业负荷数据")
    company_load_data = loader.load_company_load_data()
    
    # 5. 加载外部数据
    logger.info("\n步骤3: 加载外部数据")
    temperature_data = loader.load_temperature_data()
    company_mapping = loader.load_company_temperature_mapping()
    company_info = loader.load_company_info()
    
    # 6. 数据清洗
    logger.info("\n步骤4: 数据清洗")
    market_load_cleaned = processor.clean_data(market_load_data, target_column='load')
    
    company_load_cleaned = {}
    for company, df in company_load_data.items():
        company_load_cleaned[company] = processor.clean_data(df, target_column='load')
    
    # 7. 按不同层级聚合
    logger.info("\n步骤5: 按层级聚合数据")
    
    # 全市场数据（直接使用market_load_cleaned，添加company列）
    market_aggregated = market_load_cleaned.copy()
    if 'company' not in market_aggregated.columns:
        market_aggregated['company'] = '全市场'
    
    # 确保date列是date类型
    if 'date' in market_aggregated.columns:
        market_aggregated['date'] = pd.to_datetime(market_aggregated['date']).dt.date
    
    # 企业级数据
    if company_load_cleaned:
        company_aggregated = pd.concat(
            [df.assign(company=company) for company, df in company_load_cleaned.items()],
            ignore_index=True
        )
        # 确保date列是date类型
        if 'date' in company_aggregated.columns:
            company_aggregated['date'] = pd.to_datetime(company_aggregated['date']).dt.date
    else:
        logger.warning("没有企业数据，跳过企业级聚合")
        company_aggregated = pd.DataFrame()
    
    # 8. 创建宽表
    logger.info("\n步骤6: 创建宽表")
    
    # 全市场宽表
    if not market_aggregated.empty:
        market_wide = processor.create_wide_table(
            market_aggregated,
            id_columns=['date', 'company'],
            value_column='load',
            time_column='time_point'
        )
    else:
        logger.warning("全市场数据为空，跳过宽表创建")
        market_wide = pd.DataFrame()
    
    # 企业宽表
    if not company_aggregated.empty:
        company_wide = processor.create_wide_table(
            company_aggregated,
            id_columns=['date', 'company'],
            value_column='load',
            time_column='time_point'
        )
    else:
        logger.warning("企业数据为空，跳过宽表创建")
        company_wide = pd.DataFrame()
    
    # 9. 保存处理后的数据
    logger.info("\n步骤7: 保存处理后的数据")
    output_dir = Path(config.get('output_dir', 'processed/load_data'))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'wide_table').mkdir(parents=True, exist_ok=True)
    
    # 保存清洗后的数据
    if not market_load_cleaned.empty:
        market_load_cleaned.to_parquet(output_dir / 'market_load_cleaned.parquet', index=False)
        logger.info(f"已保存全市场清洗数据: {output_dir / 'market_load_cleaned.parquet'}")
        logger.info(f"  数据形状: {market_load_cleaned.shape}")
    
    if company_load_cleaned:
        company_all = pd.concat(company_load_cleaned.values(), ignore_index=True)
        company_all.to_parquet(output_dir / 'company_load_cleaned.parquet', index=False)
        logger.info(f"已保存企业清洗数据: {output_dir / 'company_load_cleaned.parquet'}")
        logger.info(f"  数据形状: {company_all.shape}")
        logger.info(f"  企业数量: {len(company_load_cleaned)}")
    
    # 保存宽表
    if not market_wide.empty:
        market_wide.to_parquet(output_dir / 'wide_table' / 'market_wide.parquet', index=False)
        logger.info(f"已保存全市场宽表: {output_dir / 'wide_table' / 'market_wide.parquet'}")
        logger.info(f"  数据形状: {market_wide.shape}")
    
    if not company_wide.empty:
        company_wide.to_parquet(output_dir / 'wide_table' / 'company_wide.parquet', index=False)
        logger.info(f"已保存企业宽表: {output_dir / 'wide_table' / 'company_wide.parquet'}")
        logger.info(f"  数据形状: {company_wide.shape}")
    
    # 输出统计信息
    logger.info("\n" + "=" * 60)
    logger.info("负荷数据处理完成")
    logger.info("=" * 60)
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"\n数据统计:")
    if not market_load_cleaned.empty:
        logger.info(f"  全市场数据: {len(market_load_cleaned)} 条记录")
        logger.info(f"  时间范围: {market_load_cleaned['datetime'].min()} 至 {market_load_cleaned['datetime'].max()}")
    if company_load_cleaned:
        logger.info(f"  企业数据: {len(company_load_cleaned)} 个企业")
        total_company_records = sum(len(df) for df in company_load_cleaned.values())
        logger.info(f"  总记录数: {total_company_records} 条")


if __name__ == "__main__":
    main()
