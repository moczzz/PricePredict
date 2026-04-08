"""
电价数据处理器
清洗、异常值处理，并输出日粒度聚合表（用于特征与目标构造）。
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
from loguru import logger


class PriceDataProcessor:
    """电价数据处理器"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.missing_threshold = self.config.get("missing_threshold", 0.5)
        self.outlier_method = self.config.get("outlier_method", "3sigma")
        self.price_cap = self.config.get("price_cap")
        self.fill_missing = self.config.get("fill_missing", "interpolate")

    def clean_data(
        self,
        df: pd.DataFrame,
        value_columns: Optional[list] = None,
    ) -> pd.DataFrame:
        """
        清洗电价数据：缺失、异常值。

        Args:
            df: 长表，需含 date, time_point, 日前电价, 实时电价
            value_columns: 要清洗的数值列，默认 ['日前电价','实时电价']
        """
        if value_columns is None:
            value_columns = [c for c in ["日前电价", "实时电价"] if c in df.columns]
        df = df.copy()

        for col in value_columns:
            if col not in df.columns:
                continue
            ser = pd.to_numeric(df[col], errors="coerce")
            missing = ser.isna().sum()
            if missing > 0:
                if self.fill_missing == "interpolate" and "date" in df.columns:
                    df = df.sort_values(["date", "time_point"])
                    df[col] = ser.interpolate(method="linear").bfill().ffill()
                elif self.fill_missing == "zero":
                    df[col] = ser.fillna(0)
                else:
                    df[col] = ser
            else:
                df[col] = ser

            if self.price_cap is not None:
                df.loc[df[col] > self.price_cap, col] = np.nan
                df[col] = df[col].ffill().bfill()

            if self.outlier_method == "3sigma":
                mu, std = df[col].mean(), df[col].std()
                if std and std > 0:
                    df.loc[np.abs(df[col] - mu) > 3 * std, col] = np.nan
                    df[col] = df[col].fillna(mu)

        logger.info(f"电价清洗完成，形状 {df.shape}")
        return df

    def to_daily_aggregates(
        self,
        df: pd.DataFrame,
        value_columns: Optional[list] = None,
        extra_numeric_columns: Optional[list] = None,
    ) -> pd.DataFrame:
        """
        按日聚合：电价列用 mean/max/min/std；其余数值列（如能源、负荷、气象）用 mean。

        Returns:
            daily DataFrame: date, 日前_mean, 日前_max, 日前_min, 日前_std, 实时_* , 以及 extra 列的 _mean
        """
        if "date" not in df.columns:
            raise ValueError("需包含 date 列")
        price_cols = value_columns or [c for c in ["日前电价", "实时电价"] if c in df.columns]
        agg_dict = {}
        for col in price_cols:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                agg_dict[col] = ["mean", "max", "min", "std"]
        if extra_numeric_columns:
            for col in extra_numeric_columns:
                if col in df.columns and pd.api.types.is_numeric_dtype(df[col]) and col not in agg_dict:
                    agg_dict[col] = ["mean"]
        if not agg_dict:
            return pd.DataFrame()

        daily = df.groupby("date").agg(agg_dict)
        new_cols = []
        for c in daily.columns:
            if isinstance(c, tuple):
                name = str(c[0]).replace("电价", "").strip() or c[0]
                suf = c[1]
                new_cols.append(f"{name}_{suf}")
            else:
                new_cols.append(c)
        daily.columns = new_cols
        daily = daily.reset_index()
        daily["date"] = pd.to_datetime(daily["date"])
        logger.info(f"日聚合表形状: {daily.shape}")
        return daily
