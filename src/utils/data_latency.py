"""数据滞后（D-n）过滤工具。

说明：项目早期版本使用“以数据自身最大时间回退 D-n 天”的方式做截断。
为了支持“每次预测时，数据固定截至 D-5 的 12:00（以预测日 D 为基准）”，
本模块额外提供按参考时间计算的截止点函数。
"""
from __future__ import annotations

from typing import Optional, Union

import pandas as pd
from loguru import logger


def compute_d_minus_cutoff(
    reference_time: Union[str, pd.Timestamp],
    latency_days: float,
    cutoff_hour: int = 12,
    tz: Optional[str] = None,
) -> pd.Timestamp:
    """
    以预测参考时间 reference_time 所在“日期 D”为基准，计算截止点：D-latency_days 的 cutoff_hour:00。

    示例：reference_time=2026-03-18 09:00，latency_days=5，cutoff_hour=12
         -> 2026-03-13 12:00

    注意：latency_days 允许为小数，但若不是整数天，将按 Timedelta(days=latency_days) 回退后再对齐小时。
    """
    ref = pd.to_datetime(reference_time)
    if tz:
        # 若 ref 无时区，先本地化；若有时区，转换
        if ref.tzinfo is None:
            ref = ref.tz_localize(tz)
        else:
            ref = ref.tz_convert(tz)

    d0 = ref.normalize()
    cutoff = (d0 - pd.Timedelta(days=float(latency_days))) + pd.Timedelta(hours=int(cutoff_hour))
    return cutoff


def apply_latency_cutoff(
    df: pd.DataFrame,
    time_col: str,
    latency_days: Optional[float],
    desc: str = "数据",
) -> pd.DataFrame:
    """
    根据“当天只能拿到 D-latency_days”逻辑，过滤超出可用窗口的数据。

    Args:
        df: 输入数据。
        time_col: 时间列名称，需可被解析为 datetime。
        latency_days: 滞后天数，<=0 或 None 表示不做处理。
        desc: 日志中用于描述数据来源的前缀。
    """
    if df is None or df.empty:
        return df

    if latency_days is None:
        return df

    try:
        latency_value = float(latency_days)
    except (TypeError, ValueError):
        logger.warning(f"{desc}滞后过滤失败：latency_days={latency_days} 无法转换为数字")
        return df

    if latency_value <= 0:
        return df

    if time_col not in df.columns:
        logger.warning(f"{desc}滞后过滤失败：缺少时间列 {time_col}")
        return df

    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    max_time = df[time_col].max()
    cutoff_time = max_time - pd.Timedelta(days=latency_value)

    filtered_df = df[df[time_col] <= cutoff_time]
    removed = len(df) - len(filtered_df)

    logger.info(
        f"{desc}按 D-{int(latency_value)} 滞后过滤：最新可用数据截至 {cutoff_time}, "
        f"剔除 {removed} 条，剩余 {len(filtered_df)} 条"
    )

    if filtered_df.empty:
        logger.warning(f"{desc}滞后过滤后无可用数据，请检查配置或原始数据时间范围")

    return filtered_df


def apply_latency_cutoff_by_reference(
    df: pd.DataFrame,
    time_col: str,
    reference_time: Union[str, pd.Timestamp],
    latency_days: Optional[float],
    cutoff_hour: int = 12,
    desc: str = "数据",
    tz: Optional[str] = None,
) -> pd.DataFrame:
    """
    按“以预测参考时间为基准”的 D-n 截止点过滤数据：仅保留 time_col <= cutoff。

    这是为“每次预测时数据截至 D-5 的 12 点”提供的确定性实现。
    """
    if df is None or df.empty:
        return df

    if latency_days is None:
        return df

    try:
        latency_value = float(latency_days)
    except (TypeError, ValueError):
        logger.warning(f"{desc}滞后过滤失败：latency_days={latency_days} 无法转换为数字")
        return df

    if latency_value <= 0:
        return df

    if time_col not in df.columns:
        logger.warning(f"{desc}滞后过滤失败：缺少时间列 {time_col}")
        return df

    cutoff_time = compute_d_minus_cutoff(
        reference_time=reference_time,
        latency_days=latency_value,
        cutoff_hour=cutoff_hour,
        tz=tz,
    )

    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    filtered_df = df[df[time_col] <= cutoff_time]
    removed = len(df) - len(filtered_df)

    logger.info(
        f"{desc}按 D-{latency_value:g} 截止点过滤：参考时间={pd.to_datetime(reference_time)}，"
        f"最新可用数据截至 {cutoff_time}, 剔除 {removed} 条，剩余 {len(filtered_df)} 条"
    )

    if filtered_df.empty:
        logger.warning(f"{desc}滞后过滤后无可用数据，请检查 reference_time 或原始数据时间范围")

    return filtered_df
