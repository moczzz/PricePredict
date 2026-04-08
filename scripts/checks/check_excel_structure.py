#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查Excel文件结构"""
import pandas as pd
import os
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent

# 检查一个文件的结构
file_path = project_root / "data/SD06-2023年历史电量/售电公司分时企业详情列表2026-01-20 16_46_05.xlsx"

print("检查文件:", file_path)
print("=" * 60)

# 读取第一个sheet
xl_file = pd.ExcelFile(file_path)
print(f"Sheet名称: {xl_file.sheet_names}")

# 读取第一个sheet
df = pd.read_excel(file_path, sheet_name=0, nrows=10)
print(f"\n列名: {df.columns.tolist()}")
print(f"\n数据形状: {df.shape}")
print(f"\n前5行数据:")
print(df.head())
