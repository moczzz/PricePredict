#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查宽表批次文件
"""
from pathlib import Path
import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent

batch_dir = project_root / 'processed/features_engineered/load/prediction_tables/company_batches'
files = sorted(batch_dir.glob('company_wide_table_batch_*.parquet'))

print(f"生成的批次文件数量: {len(files)}")
print("\n批次文件信息:")
print("-" * 80)

total_rows = 0
total_size = 0

for f in files:
    df = pd.read_parquet(f)
    file_size = f.stat().st_size / (1024 * 1024)  # MB
    total_rows += len(df)
    total_size += file_size
    
    print(f"{f.name}:")
    print(f"  形状: {df.shape}")
    print(f"  文件大小: {file_size:.2f} MB")
    print(f"  列数: {len(df.columns)}")
    if 'company' in df.columns:
        print(f"  企业数: {df['company'].nunique()}")
    if 'date' in df.columns:
        print(f"  日期数: {df['date'].nunique()}")
    print()

print("-" * 80)
print(f"总计:")
print(f"  总行数: {total_rows:,}")
print(f"  总文件大小: {total_size:.2f} MB")
print(f"  平均每批行数: {total_rows // len(files):,}" if files else "")
