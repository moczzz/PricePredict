#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查数据文件结构"""
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent

# 检查全市场负荷数据
print("=" * 60)
print("检查全市场负荷数据")
print("=" * 60)
market_file = project_root / 'data/2023-2025全市场负荷数据20260115.xlsx'
if market_file.exists():
    xl = pd.ExcelFile(market_file)
    print(f"Sheet names: {xl.sheet_names}")
    
    # 检查第一个sheet的详细结构
    if len(xl.sheet_names) > 0:
        # 读取更多行查看结构
        df = pd.read_excel(market_file, sheet_name=0, nrows=20)
        print(f"\n前20行数据:")
        print(df.head(20))
        
        # 尝试跳过前几行
        df2 = pd.read_excel(market_file, sheet_name=0, header=4, nrows=10)
        print(f"\n跳过前4行后的列名: {df2.columns.tolist()}")
        print(f"\n跳过前4行后的数据:")
        print(df2.head())

# 检查企业负荷数据
print("\n" + "=" * 60)
print("检查企业负荷数据")
print("=" * 60)
company_file = project_root / 'data/2025年历史电量及预测偏差/SD06-2025年用户电量/售电公司分时企业详情列表2025-03-17 09_41_29.xlsx'
if company_file.exists():
    xl = pd.ExcelFile(company_file)
    print(f"Sheet names: {xl.sheet_names}")
    if len(xl.sheet_names) > 0:
        df = pd.read_excel(company_file, sheet_name=0, nrows=20)
        print(f"\n列名: {df.columns.tolist()}")
        print(f"\n前10行数据:")
        print(df.head(10))
        
        # 检查日期格式
        print(f"\n日期列示例: {df['日期'].head()}")
        print(f"\n企业名称列示例: {df['购电用户名称'].unique()[:5]}")
