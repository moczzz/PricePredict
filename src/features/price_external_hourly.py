"""
价格模型外部小时特征加载与合并：
- data/2023-2025全市场负荷数据20260115.xlsx
- data/报价分布模板（新）.xlsx
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
from loguru import logger


def _safe_name(s: str) -> str:
    s = str(s).strip().replace(" ", "_")
    out = []
    for ch in s:
        if ch.isalnum() or ch in ("_",):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def _parse_datetime_series(x: pd.Series) -> pd.Series:
    s = x.copy()
    dt = pd.to_datetime(s, errors="coerce", format="%Y-%m-%d %H:%M:%S")
    bad = dt.isna()
    if bad.any():
        dt2 = pd.to_datetime(s[bad], errors="coerce", format="mixed")
        dt.loc[bad] = dt2
    # 兼容 Excel 序列号日期（例如 44682.0）
    bad = dt.isna()
    if bad.any():
        num = pd.to_numeric(s[bad], errors="coerce")
        dt3 = pd.to_datetime(num, errors="coerce", unit="D", origin="1899-12-30")
        dt.loc[bad] = dt3
    return dt


def _read_sheet_hourly_features(path: Path, sheet_name: str) -> pd.DataFrame:
    # 优先按历史模板（header=4）读取；失败时退化到 header=None + skiprows=6
    try:
        df = pd.read_excel(path, sheet_name=sheet_name, header=4)
    except Exception:
        df = pd.read_excel(path, sheet_name=sheet_name, header=None, skiprows=6)

    if df is None or df.empty or len(df.columns) < 2:
        return pd.DataFrame()

    time_col = df.columns[0]
    out = pd.DataFrame()
    # 两阶段解析，避免“Could not infer format”告警，同时兼容混合格式
    dt_raw = df[time_col]
    dt = _parse_datetime_series(dt_raw)
    dt_valid_ratio = float(dt.notna().mean()) if len(dt) else 0.0
    if dt_valid_ratio < 0.8:
        logger.warning(
            f"外部特征sheet时间列可解析率过低，已跳过: file={path.name}, sheet={sheet_name}, ratio={dt_valid_ratio:.2%}"
        )
        return pd.DataFrame()
    out["datetime"] = dt
    out = out.dropna(subset=["datetime"])
    if out.empty:
        return pd.DataFrame()

    keep_cols: List[str] = []
    for c in df.columns[1:]:
        ser = pd.to_numeric(df[c], errors="coerce")
        if ser.notna().sum() == 0:
            continue
        cname = f"{_safe_name(sheet_name)}__{_safe_name(c)}"
        out[cname] = ser
        keep_cols.append(cname)

    if not keep_cols:
        return pd.DataFrame()
    out = out.dropna(subset=["datetime"]).reset_index(drop=True)
    # 统一到小时粒度：15分钟/日级数据都映射到小时，再按小时均值聚合
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce").dt.floor("h")
    feat_cols = [c for c in out.columns if c != "datetime"]
    out = out.groupby("datetime", as_index=False)[feat_cols].mean(numeric_only=True)
    return out


def load_external_hourly_features(
    project_root: Path,
    load_file: str = "2023-2025全市场负荷数据20260115.xlsx",
    quote_file: str = "报价分布模板（新）.xlsx",
) -> pd.DataFrame:
    data_dir = project_root / "data"
    f_load = data_dir / load_file
    f_quote = data_dir / quote_file

    parts: List[pd.DataFrame] = []
    for fp in [f_load, f_quote]:
        if not fp.exists():
            logger.warning(f"外部特征文件不存在，跳过: {fp}")
            continue
        try:
            xl = pd.ExcelFile(fp)
        except BaseException as e:
            logger.warning(f"无法打开外部特征文件，跳过: {fp}, err={e}")
            continue
        for sn in xl.sheet_names:
            try:
                p = _read_sheet_hourly_features(fp, sn)
                if not p.empty:
                    parts.append(p)
            except BaseException as e:
                # 某个 sheet 损坏/格式异常时，跳过而不影响整体训练
                logger.warning(f"读取外部特征sheet失败，已跳过: file={fp.name}, sheet={sn}, err={e}")
                continue

    if not parts:
        return pd.DataFrame(columns=["datetime"])

    merged = parts[0]
    for p in parts[1:]:
        merged = merged.merge(p, on="datetime", how="outer")
    merged = merged.sort_values("datetime").drop_duplicates(subset=["datetime"]).reset_index(drop=True)
    return merged


def merge_external_hourly_features(
    df: pd.DataFrame,
    project_root: Path,
    time_col: str = "datetime",
    load_file: str = "2023-2025全市场负荷数据20260115.xlsx",
    quote_file: str = "报价分布模板（新）.xlsx",
) -> pd.DataFrame:
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    ext = load_external_hourly_features(project_root, load_file=load_file, quote_file=quote_file)
    if ext.empty or len(ext.columns) <= 1:
        return out
    out = out.merge(ext, left_on=time_col, right_on="datetime", how="left", suffixes=("", "_ext"))
    if "datetime_ext" in out.columns:
        out = out.drop(columns=["datetime_ext"])
    # 外部特征缺失用时序前后填充，保证未来时段也有可用值
    ext_cols = [c for c in out.columns if "__" in str(c)]
    if ext_cols:
        out = out.sort_values(time_col).reset_index(drop=True)
        out[ext_cols] = out[ext_cols].ffill().bfill()
    return out

