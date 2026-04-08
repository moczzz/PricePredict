#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试数据加载功能"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data import LoadDataLoader
from loguru import logger

# 设置日志
logger.remove()
logger.add(sys.stdout, level="INFO")

# 测试数据加载
loader = LoadDataLoader({
    'data_path': str(project_root / 'data'),
    'external_data_path': str(project_root / 'data/external')
})

print("=" * 60)
print("测试全市场负荷数据加载")
print("=" * 60)
try:
    market_data = loader.load_market_load_data()
    print(f"加载成功！数据形状: {market_data.shape}")
    print(f"列名: {market_data.columns.tolist()}")
    print(f"\n前5行数据:")
    print(market_data.head())
except Exception as e:
    print(f"加载失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("测试企业负荷数据加载")
print("=" * 60)
try:
    company_data = loader.load_company_load_data()
    print(f"加载成功！共 {len(company_data)} 个企业")
    if company_data:
        first_company = list(company_data.keys())[0]
        print(f"\n第一个企业: {first_company}")
        print(f"数据形状: {company_data[first_company].shape}")
        print(f"列名: {company_data[first_company].columns.tolist()}")
        print(f"\n前5行数据:")
        print(company_data[first_company].head())
except Exception as e:
    print(f"加载失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("测试气温数据加载")
print("=" * 60)
try:
    temp_data = loader.load_temperature_data()
    print(f"加载成功！数据形状: {temp_data.shape}")
    print(f"列名: {temp_data.columns.tolist()}")
    print(f"\n前5行数据:")
    print(temp_data.head())
except Exception as e:
    print(f"加载失败: {e}")
    import traceback
    traceback.print_exc()
