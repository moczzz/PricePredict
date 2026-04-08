#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""临时脚本：查看电价相关 Excel 结构"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd

def main():
    data_dir = project_root / "data"
    out = []
    # 全市场电价数据
    p1 = data_dir / "2023-2025全市场电价数据.xlsx"
    if p1.exists():
        xl1 = pd.ExcelFile(p1)
        out.append("=== 2023-2025全市场电价数据.xlsx ===")
        out.append("Sheets: " + str(xl1.sheet_names))
        s = xl1.sheet_names[0]
        # 尝试不同 header 行
        for header in [0, 2, 3, 4]:
            df = pd.read_excel(p1, sheet_name=s, header=header, nrows=10)
            out.append(f"\nSheet [{s}] header={header} shape: {df.shape}")
            out.append("Columns: " + str(list(df.columns)))
            out.append(df.head(3).to_string())
        # 不跳表头，看原始
        df0 = pd.read_excel(p1, sheet_name=s, header=None, nrows=15)
        out.append("\nSheet first 15 rows (no header):")
        out.append(df0.to_string())
    else:
        out.append("Not found: " + str(p1))

    # 能源/电价原始数据 - 综合数据
    p2 = data_dir / "electric_price_raw_data.xlsx"
    if p2.exists():
        xl2 = pd.ExcelFile(p2)
        out.append("\n=== electric_price_raw_data.xlsx ===")
        out.append("Sheets: " + str(xl2.sheet_names))
        s0 = xl2.sheet_names[0]
        df = pd.read_excel(p2, sheet_name=s0, nrows=5)
        out.append(f"\nSheet [{s0}] shape: {df.shape}")
        out.append("Columns: " + str(list(df.columns)))
    else:
        out.append("Not found: " + str(p2))

    text = "\n".join(out)
    print(text)
    (project_root / "data" / "inspect_price_output.txt").write_text(text, encoding="utf-8")
    print("\n(also written to data/inspect_price_output.txt)")

if __name__ == "__main__":
    main()
