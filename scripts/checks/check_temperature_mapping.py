#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查企业气温数据匹配清单的结构
"""
import pandas as pd
from pathlib import Path
from loguru import logger

project_root = Path(__file__).resolve().parent.parent.parent
logger.add(project_root / "logs/load_predict.log", rotation="10 MB", level="INFO")


def check_mapping_file():
    """检查匹配文件结构"""
    file_path = project_root / '企业气温数据匹配清单.xlsx'
    
    if not file_path.exists():
        logger.error(f"文件不存在: {file_path}")
        return
    
    logger.info(f"加载文件: {file_path}")
    df = pd.read_excel(file_path)
    
    logger.info(f"数据形状: {df.shape}")
    logger.info(f"列名: {list(df.columns)}")
    
    logger.info("\n前20行数据:")
    print(df.head(20).to_string())
    
    logger.info("\n企业名称示例（前30个）:")
    if '企业名称' in df.columns:
        company_names = df['企业名称'].head(30).tolist()
        for i, name in enumerate(company_names, 1):
            logger.info(f"  {i}. {name}")
        
        # 检查是否有字母编号前缀
        logger.info("\n检查企业名称格式:")
        has_prefix = []
        no_prefix = []
        for name in df['企业名称'].dropna():
            name_str = str(name)
            # 检查是否以字母开头（可能是编号）
            if name_str and name_str[0].isalpha() and len(name_str) > 1 and name_str[1:2].isdigit():
                has_prefix.append(name_str)
            else:
                no_prefix.append(name_str)
        
        logger.info(f"  可能有字母编号前缀的企业: {len(has_prefix)}")
        logger.info(f"  无字母编号前缀的企业: {len(no_prefix)}")
        
        if has_prefix:
            logger.info("\n  有前缀的企业示例（前10个）:")
            for name in has_prefix[:10]:
                logger.info(f"    {name}")
    
    logger.info("\n气温地区示例:")
    if '气温地区' in df.columns:
        regions = df['气温地区'].unique()
        logger.info(f"  唯一地区数: {len(regions)}")
        logger.info(f"  地区列表: {list(regions)[:20]}")


if __name__ == "__main__":
    check_mapping_file()
