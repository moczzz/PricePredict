#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查处理后的数据"""
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent

print("=" * 60)
print("检查处理后的负荷数据")
print("=" * 60)

# 1. 检查全市场数据
print("\n1. 全市场清洗数据:")
market_path = project_root / "processed/load_data/market_load_cleaned.parquet"
if market_path.exists():
    df = pd.read_parquet(market_path)
    print(f"   形状: {df.shape}")
    print(f"   列: {list(df.columns)}")
    print(f"   时间范围: {df['datetime'].min()} 到 {df['datetime'].max()}")
    print(f"   前3行:")
    print(df.head(3))
else:
    print("   文件不存在")

# 2. 检查全市场宽表
print("\n2. 全市场宽表:")
market_wide_path = project_root / "processed/load_data/wide_table/market_wide.parquet"
if market_wide_path.exists():
    df = pd.read_parquet(market_wide_path)
    print(f"   形状: {df.shape}")
    print(f"   前5列: {list(df.columns[:5])}")
    print(f"   后5列: {list(df.columns[-5:])}")
    print(f"   前3行（前10列）:")
    print(df.iloc[:3, :10])
else:
    print("   文件不存在")

# 3. 检查企业数据
print("\n3. 企业清洗数据:")
company_path = project_root / "processed/load_data/company_load_cleaned.parquet"
if company_path.exists():
    df = pd.read_parquet(company_path)
    print(f"   形状: {df.shape}")
    print(f"   列: {list(df.columns)}")
    if 'company' in df.columns:
        print(f"   企业数量: {df['company'].nunique()}")
        print(f"   前5个企业: {df['company'].unique()[:5].tolist()}")
    print(f"   前3行:")
    print(df.head(3))
else:
    print("   文件不存在")

# 4. 检查企业宽表
print("\n4. 企业宽表:")
company_wide_path = project_root / "processed/load_data/wide_table/company_wide.parquet"
if company_wide_path.exists():
    df = pd.read_parquet(company_wide_path)
    print(f"   形状: {df.shape}")
    print(f"   前5列: {list(df.columns[:5])}")
    print(f"   后5列: {list(df.columns[-5:])}")
    if 'company' in df.columns:
        print(f"   企业数量: {df['company'].nunique()}")
    print(f"   前3行（前10列）:")
    print(df.iloc[:3, :10])
else:
    print("   文件不存在")

print("\n" + "=" * 60)
print("检查完成")
print("=" * 60)
