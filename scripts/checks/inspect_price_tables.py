# -*- coding: utf-8 -*-
"""查看电价两张宽表结构"""
import sys
from pathlib import Path
import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

def main():
    out = []
    # 1) price_cleaned.parquet
    p1 = project_root / "processed/price_data/price_cleaned.parquet"
    if p1.exists():
        df1 = pd.read_parquet(p1)
        out.append("=== price_cleaned.parquet ===")
        out.append(f"形状: {df1.shape[0]} 行 × {df1.shape[1]} 列")
        out.append("列名:")
        for i, c in enumerate(df1.columns):
            out.append(f"  {i+1}. {c} ({df1[c].dtype})")
        out.append("")
    else:
        out.append(f"未找到: {p1}\n")

    # 2) price_daily.parquet
    p2 = project_root / "processed/price_data/price_daily.parquet"
    if p2.exists():
        df2 = pd.read_parquet(p2)
        out.append("=== price_daily.parquet ===")
        out.append(f"形状: {df2.shape[0]} 行 × {df2.shape[1]} 列")
        out.append("列名:")
        for i, c in enumerate(df2.columns):
            out.append(f"  {i+1}. {c} ({df2[c].dtype})")
    else:
        out.append(f"未找到: {p2}")

    text = "\n".join(out)
    print(text)
    (project_root / "data" / "price_tables_structure.txt").write_text(text, encoding="utf-8")
    print("\n(已写入 data/price_tables_structure.txt)")

if __name__ == "__main__":
    main()
