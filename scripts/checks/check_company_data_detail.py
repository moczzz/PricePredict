#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""详细检查企业数据格式"""
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent

company_file = project_root / 'data/2025年历史电量及预测偏差/SD06-2025年用户电量/售电公司分时企业详情列表2025-03-17 09_41_29.xlsx'

df = pd.read_excel(company_file, sheet_name='模板', nrows=50)

print("列名:", df.columns.tolist())
print("\n前10行数据:")
print(df.head(10))

# 检查一个企业的完整数据
if len(df) > 0:
    company_name = df['购电用户名称'].iloc[0]
    print(f"\n企业 '{company_name}' 的数据:")
    company_df = df[df['购电用户名称'] == company_name]
    print(f"该企业有 {len(company_df)} 天的数据")
    print(company_df[['日期', '00:00', '01:00', '02:00']].head())
