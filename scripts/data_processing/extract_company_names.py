#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
提取三个数据源中的所有企业名称
"""
import pandas as pd
import os
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent


def extract_companies_from_excel(file_path):
    """从Excel文件中提取企业名称"""
    companies = set()
    try:
        xl_file = pd.ExcelFile(file_path)
        for sheet_name in xl_file.sheet_names:
            try:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                company_columns = []
                for col in df.columns:
                    col_str = str(col).strip()
                    if any(keyword in col_str for keyword in ['企业名称', '用户名称', '购电用户名称', '用电户名称', '公司名称']):
                        company_columns.append(col)
                    elif any(keyword in col_str.lower() for keyword in ['company name', 'enterprise name', 'user name']):
                        company_columns.append(col)
                if not company_columns:
                    for col in df.columns:
                        col_str = str(col).strip()
                        if '名称' in col_str or '公司' in col_str:
                            company_columns.append(col)
                for col in company_columns:
                    values = df[col].dropna().astype(str)
                    for val in values:
                        val_str = str(val).strip()
                        if val_str and val_str != 'nan' and not val_str.replace('.', '').replace('-', '').isdigit():
                            if len(val_str) > 1 and not val_str.startswith(('00:', '01:', '2023', '2024', '2025')):
                                companies.add(val_str)
            except Exception as e:
                print(f"    读取sheet {sheet_name} 时出错: {e}")
                continue
    except Exception as e:
        print(f"  读取文件 {file_path} 时出错: {e}")
    return companies


def extract_from_directory(dir_path):
    """从目录中所有Excel文件提取企业名称"""
    companies = set()
    if not os.path.exists(dir_path):
        print(f"目录不存在: {dir_path}")
        return companies
    files = []
    for root, dirs, filenames in os.walk(dir_path):
        for filename in filenames:
            if filename.endswith(('.xlsx', '.xls')):
                files.append(os.path.join(root, filename))
    print(f"  找到 {len(files)} 个文件")
    for file_path in files:
        print(f"  处理: {os.path.basename(file_path)}")
        file_companies = extract_companies_from_excel(file_path)
        companies.update(file_companies)
        print(f"    提取到 {len(file_companies)} 个企业名称")
    return companies


def main():
    print("=" * 60)
    print("提取企业名称")
    print("=" * 60)
    all_companies = set()
    source_stats = {}
    dir1 = str(project_root / "data/2025年历史电量及预测偏差")
    print("\n1. 处理 2025年历史电量及预测偏差...")
    companies1 = extract_from_directory(dir1)
    all_companies.update(companies1)
    source_stats['2025年历史电量及预测偏差'] = len(companies1)
    print(f"  总计: {len(companies1)} 个企业名称")
    dir2 = str(project_root / "data/SD06-2023年历史电量")
    print("\n2. 处理 SD06-2023年历史电量...")
    companies2 = extract_from_directory(dir2)
    all_companies.update(companies2)
    source_stats['SD06-2023年历史电量'] = len(companies2)
    print(f"  总计: {len(companies2)} 个企业名称")
    dir3 = str(project_root / "data/SD06-2024年历史电量")
    print("\n3. 处理 SD06-2024年历史电量...")
    companies3 = extract_from_directory(dir3)
    all_companies.update(companies3)
    source_stats['SD06-2024年历史电量'] = len(companies3)
    print(f"  总计: {len(companies3)} 个企业名称")
    filtered_companies = []
    for c in all_companies:
        c_str = str(c).strip()
        if (c_str and len(c_str) > 1 and
            not c_str.replace('.', '').replace('-', '').replace('_', '').isdigit() and
            not c_str.startswith(('00:', '01:', '2023', '2024', '2025', '2026')) and
            c_str != 'nan' and c_str != 'None'):
            filtered_companies.append(c_str)
    sorted_companies = sorted(list(set(filtered_companies)))
    print("\n" + "=" * 60)
    print(f"总计提取到 {len(sorted_companies)} 个唯一企业名称")
    print("=" * 60)
    output_file = project_root / "企业名称清单.md"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# 企业名称清单\n\n")
        f.write("本清单包含从以下三个数据源提取的所有企业名称：\n\n")
        f.write(f"1. **2025年历史电量及预测偏差**：{source_stats['2025年历史电量及预测偏差']} 个\n")
        f.write(f"2. **SD06-2023年历史电量**：{source_stats['SD06-2023年历史电量']} 个\n")
        f.write(f"3. **SD06-2024年历史电量**：{source_stats['SD06-2024年历史电量']} 个\n\n")
        f.write(f"**总计：{len(sorted_companies)} 个唯一企业名称**\n\n")
        f.write("---\n\n")
        f.write("## 企业名称列表\n\n")
        for i, company in enumerate(sorted_companies, 1):
            f.write(f"{i}. {company}\n")
    print(f"\n企业名称清单已保存到: {output_file}")
    print(f"\n前20个企业名称预览:")
    for i, company in enumerate(sorted_companies[:20], 1):
        print(f"  {i}. {company}")


if __name__ == "__main__":
    main()
