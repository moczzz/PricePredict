#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试企业数据加载"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data import LoadDataLoader
from loguru import logger

logger.remove()
logger.add(sys.stdout, level="INFO")

loader = LoadDataLoader({
    'data_path': str(project_root / 'data'),
    'external_data_path': str(project_root)
})

print("测试企业数据加载...")
company_data = loader.load_company_load_data()

print(f"\n加载了 {len(company_data)} 个企业的数据")
if company_data:
    print(f"\n前5个企业:")
    for i, company in enumerate(list(company_data.keys())[:5]):
        print(f"  {i+1}. {company}")
        print(f"     数据形状: {company_data[company].shape}")
        print(f"     列名: {company_data[company].columns.tolist()}")
        print(f"     前3行:")
        print(company_data[company].head(3))
        print()
