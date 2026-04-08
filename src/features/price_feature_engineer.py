"""
电价特征工程器
基于日粒度电价表构造时间/滞后/滚动特征，并生成三类预测表：
D+1~D+4 日前电价、下月平均日前电价、D+1~D+4 日前vs实时谁更高。
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
from loguru import logger
import holidays


class PriceFeatureEngineer:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        eng = self.config.get("engineer", {})
        self.lag_days = eng.get("lag_days", [1, 2, 3, 7])
        self.rolling_windows = eng.get("rolling_windows", [7, 14, 30])
        self.data_latency_days = int(eng.get("data_latency_days", 0))
        targets = self.config.get("targets", {})
        self.horizons_days = targets.get("horizons_days", [1, 2, 3, 4])
        self.monthly_cutoff_day = targets.get("monthly_cutoff_day", 15)
        self.da_vs_rt_horizons = targets.get("da_vs_rt_horizons", [1, 2, 3, 4])
        self.china_holidays = holidays.China(years=range(2020, 2030))

    def load_and_merge_temperature_daily(
        self,
        daily: pd.DataFrame,
        project_root: Path,
    ) -> pd.DataFrame:
        """
        加载广州市天河区小时气温 CSV，按日聚合为 气温_mean/min/max，按 date 合并进日表。
        同时保证日表含有 is_holiday、is_weekend（若尚未有则在本方法内先算时间特征再合并气温）。
        """
        ext_path = Path(self.config.get("external_data_path", "data/external"))
        temp_file = self.config.get("temperature_file", "hourly_temperature_2023_2025.csv")
        region = self.config.get("temperature_region", "广州市天河区")
        dt_col = self.config.get("temperature_datetime_col", "datetime")
        val_col = self.config.get("temperature_value_col", "temp")
        path = project_root / ext_path / temp_file
        if not path.exists():
            logger.warning(f"气温文件不存在: {path}，跳过气温与节假日/周末特征合并")
            return daily

        df = pd.read_csv(path, encoding="utf-8")
        if "address" not in df.columns and len(df.columns) >= 3:
            df.columns = ["address", dt_col, val_col]
        if "address" not in df.columns:
            logger.warning("气温 CSV 无 address 列，跳过")
            return daily
        df = df[df["address"].astype(str).str.contains(region, na=False)].copy()
        if df.empty:
            logger.warning(f"未找到区域「{region}」的气温数据，跳过")
            return daily

        df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
        df = df.dropna(subset=[dt_col, val_col])
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df["date"] = df[dt_col].dt.date
        daily_temp = df.groupby("date")[val_col].agg(["mean", "min", "max"]).reset_index()
        daily_temp.columns = ["date", "气温_mean", "气温_min", "气温_max"]
        daily_temp["date"] = pd.to_datetime(daily_temp["date"])

        out = daily.copy()
        out["date"] = pd.to_datetime(out["date"])
        out = out.merge(daily_temp, on="date", how="left")
        logger.info(f"已合并天河区日气温特征，日期范围 {daily_temp['date'].min()} ~ {daily_temp['date'].max()}")
        return out

    def build_time_features(self, df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
        """日表增加时间特征"""
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df["year"] = df[date_col].dt.year
        df["month"] = df[date_col].dt.month
        df["day"] = df[date_col].dt.day
        df["weekday"] = df[date_col].dt.dayofweek
        df["is_weekend"] = (df["weekday"] >= 5).astype(int)
        df["day_of_year"] = df[date_col].dt.dayofyear
        df["week_of_year"] = df[date_col].dt.isocalendar().week.astype(int)
        df["is_holiday"] = df[date_col].dt.date.isin(self.china_holidays).astype(int)
        df["season"] = (df["month"] % 12 // 3 + 1)
        df["is_workday"] = ((df["weekday"] < 5) & (df["is_holiday"] == 0)).astype(int)
        return df

    def build_lag_features(
        self,
        df: pd.DataFrame,
        value_cols: List[str],
        date_col: str = "date",
    ) -> pd.DataFrame:
        """对 value_cols 做 lag_days 滞后"""
        df = df.sort_values(date_col).reset_index(drop=True)
        for col in value_cols:
            if col not in df.columns:
                continue
            for d in self.lag_days:
                if d < 1:
                    continue
                df[f"{col}_lag{d}d"] = df[col].shift(d)
        return df

    def build_rolling_features(
        self,
        df: pd.DataFrame,
        value_cols: List[str],
        date_col: str = "date",
    ) -> pd.DataFrame:
        """对 value_cols 做滚动 mean/std/max/min"""
        df = df.sort_values(date_col).reset_index(drop=True)
        for col in value_cols:
            if col not in df.columns:
                continue
            for w in self.rolling_windows:
                if w < 1:
                    continue
                df[f"{col}_roll{w}_mean"] = df[col].rolling(window=w, min_periods=1).mean()
                df[f"{col}_roll{w}_std"] = df[col].rolling(window=w, min_periods=1).std()
                df[f"{col}_roll{w}_max"] = df[col].rolling(window=w, min_periods=1).max()
                df[f"{col}_roll{w}_min"] = df[col].rolling(window=w, min_periods=1).min()
        return df

    def build_all_daily_features(self, daily: pd.DataFrame) -> pd.DataFrame:
        """从日表构造全部特征（时间+滞后+滚动）；含日前/实时、气温、以及 is_weekend/is_holiday"""
        value_cols = [
            c for c in daily.columns
            if ("mean" in c or "日前" in c or "实时" in c or "气温" in c)
            and c != "date"
            and pd.api.types.is_numeric_dtype(daily.get(c, pd.Series(dtype=float)))
        ]
        if not value_cols:
            value_cols = [c for c in ["日前_mean", "实时_mean"] if c in daily.columns]
        df = self.build_time_features(daily, "date")
        df = self.build_lag_features(df, value_cols, "date")
        df = self.build_rolling_features(df, value_cols, "date")
        return df

    def build_d14_targets(self, daily: pd.DataFrame) -> pd.DataFrame:
        """
        构造 D+1~D+4 日前电价目标（日均价）与 D+1~D+4 日前vs实时标签。
        要求 daily 有 date 及 日前_mean、实时_mean（或等价列）。

        data_latency_days 控制“可见窗口”：当日特征只能使用到 (标签日 - data_latency_days) 之前的数据。
        对于预测 D+1~D+4，若 data_latency_days=5，则行 date 代表“我们目前的数据截至 D-5”，
        目标对应的是 date + 5 + h（即未来 D+1~D+4）。
        """
        da_col = next((c for c in daily.columns if "日前" in c and "mean" in c), None)
        rt_col = next((c for c in daily.columns if "实时" in c and "mean" in c), None)
        if da_col is None:
            da_col = "日前_mean" if "日前_mean" in daily.columns else None
        if rt_col is None:
            rt_col = "实时_mean" if "实时_mean" in daily.columns else None
        if not da_col or da_col not in daily.columns:
            raise ValueError("日表需包含日前日均价列（如 日前_mean）")

        df = daily[["date"]].copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        merged = daily.copy()
        merged["date"] = pd.to_datetime(merged["date"])

        latency = int(self.data_latency_days) if self.data_latency_days is not None else 0

        for h in self.horizons_days:
            future = merged[["date", da_col]].copy()
            # 将标签日 (date_label) 映射到特征日：date_feature = date_label - (latency + h)
            # 这里反向操作：以特征日为基准，将标签日平移回当前 date 以便 merge
            future["date"] = future["date"] - pd.Timedelta(days=latency + h)
            future = future.rename(columns={da_col: f"y_日前_D{h}"})
            df = df.merge(future, on="date", how="left")

        if rt_col and rt_col in merged.columns:
            for h in self.da_vs_rt_horizons:
                f_da = merged[["date", da_col]].copy()
                f_da["date"] = f_da["date"] - pd.Timedelta(days=latency + h)
                f_rt = merged[["date", rt_col]].copy()
                f_rt["date"] = f_rt["date"] - pd.Timedelta(days=latency + h)
                f_rt = f_rt.rename(columns={rt_col: "rt"})
                f_da = f_da.rename(columns={da_col: "da"})
                f_da = f_da.merge(f_rt, on="date", how="left")
                f_da[f"y_日前高于实时_D{h}"] = (f_da["da"] > f_da["rt"]).astype(int)
                df = df.merge(
                    f_da[["date", f"y_日前高于实时_D{h}"]],
                    on="date",
                    how="left",
                )
        return df

    def build_monthly_avg_target(self, daily: pd.DataFrame) -> pd.DataFrame:
        """
        下月平均日前电价：样本为每月 cutoff_day 日，目标为下月日均日前（数据截至本月15日）。
        """
        da_col = next((c for c in daily.columns if "日前" in c and "mean" in c), "日前_mean")
        if da_col not in daily.columns:
            return pd.DataFrame()

        daily = daily.copy()
        daily["date"] = pd.to_datetime(daily["date"])
        daily["month_key"] = daily["date"].dt.to_period("M")
        month_avg = daily.groupby("month_key")[da_col].mean()
        from calendar import monthrange

        rows = []
        for month_key in month_avg.index:
            next_key = month_key + 1
            if next_key not in month_avg.index:
                continue
            y, m = month_key.year, month_key.month
            cutoff = min(self.monthly_cutoff_day, monthrange(y, m)[1])
            pred_date = pd.Timestamp(year=y, month=m, day=cutoff)
            rows.append({
                "date": pred_date,
                "y_下月日均日前": month_avg.loc[next_key],
            })
        return pd.DataFrame(rows)

    def merge_features_and_targets(
        self,
        features: pd.DataFrame,
        targets_d14: pd.DataFrame,
        targets_monthly: pd.DataFrame,
    ) -> tuple:
        """
        合并特征与三类目标，返回三个预测表（可分别用于训练）。
        """
        features = features.copy()
        features["date"] = pd.to_datetime(features["date"])
        targets_d14 = targets_d14.copy()
        targets_d14["date"] = pd.to_datetime(targets_d14["date"])
        pred_d14 = features.merge(
            targets_d14,
            on="date",
            how="inner",
            suffixes=("", "_y"),
        )
        pred_d14 = pred_d14[[c for c in pred_d14.columns if not c.endswith("_y")]]

        pred_monthly = pd.DataFrame()
        if not targets_monthly.empty:
            targets_monthly["date"] = pd.to_datetime(targets_monthly["date"])
            pred_monthly = features.merge(
                targets_monthly[["date", "y_下月日均日前"]],
                on="date",
                how="inner",
            )

        da_vs_rt_cols = [c for c in pred_d14.columns if c.startswith("y_日前高于实时")]
        pred_da_vs_rt = pred_d14.dropna(subset=da_vs_rt_cols).copy() if da_vs_rt_cols else pd.DataFrame()

        return pred_d14, pred_monthly, pred_da_vs_rt
