#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查企业名称格式
"""
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent

# 加载特征数据中的企业名称
df_features = pd.read_parquet(project_root / 'processed/features_engineered/load/company_features.parquet')
companies_features = df_features['company'].unique()[:30]

# 加载匹配文件中的企业名称
df_mapping = pd.read_excel(project_root / '企业气温数据匹配清单.xlsx')
companies_mapping = df_mapping['企业名称'].head(30).tolist()

print("特征数据中的企业名称（前30个）:")
for i, c in enumerate(companies_features, 1):
    print(f"{i}. {c}")

print("\n匹配文件中的企业名称（前30个）:")
for i, c in enumerate(companies_mapping, 1):
    print(f"{i}. {c}")

# 检查匹配情况
print("\n检查匹配情况:")
matched = 0
unmatched = []
for cf in companies_features[:20]:
    # 尝试直接匹配
    if cf in companies_mapping:
        matched += 1
    else:
        unmatched.append(cf)

print(f"直接匹配: {matched}/20")
if unmatched:
    print("未直接匹配的企业名称:")
    for u in unmatched:
        print(f"  - {u}")
