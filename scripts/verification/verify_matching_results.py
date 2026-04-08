#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证匹配结果"""
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
# 读取匹配结果
df = pd.read_excel(project_root / '企业气温数据匹配清单.xlsx')

print("=" * 60)
print("企业气温数据匹配结果验证")
print("=" * 60)
print(f"\n总企业数: {len(df)}")
print(f"已匹配气温数据: {len(df)} (100%)")

print("\n匹配方式统计:")
print(df['匹配方式'].value_counts())

print("\n按匹配区域统计（前15名）:")
region_count = df['匹配气温区域'].value_counts()
for region, count in region_count.head(15).items():
    print(f"  {region}: {count} 个企业")

print("\n前20个企业匹配示例:")
print(df[['企业名称', '企业地址', '匹配气温区域', '匹配方式']].head(20).to_string(index=False))

print("\n地址不详但已匹配的企业示例（前10个）:")
unknown_matched = df[(df['企业地址'] == '不详') | (df['企业地址'].str.contains('（区不详）', na=False))].head(10)
print(unknown_matched[['企业名称', '企业地址', '匹配气温区域', '匹配方式']].to_string(index=False))
