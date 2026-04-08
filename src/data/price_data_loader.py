"""
电价数据加载器
从两个 Excel 加载：① 2023-2025全市场电价数据（日前/实时） ② electric_price_raw_data 汇总数据（能源与电价相关）
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List
from loguru import logger


class PriceDataLoader:
    """电价数据加载器：支持全市场电价 Excel + 能源/电价原始数据 Excel"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.data_path = Path(self.config.get("data_path", "data"))
        self.price_excel = self.config.get("price_excel", "2023-2025全市场电价数据.xlsx")
        self.price_header_row = int(self.config.get("price_header_row", 4))
        self.price_skip_rows_after_header = int(self.config.get("price_skip_rows_after_header", 1))
        self.energy_excel = self.config.get("energy_excel", "electric_price_raw_data.xlsx")
        self.energy_sheet = self.config.get("energy_sheet", "汇总数据")
        self.energy_datetime_col = self.config.get("energy_datetime_col", "日期+具体时段")

    def _data_path(self, filename: str) -> Path:
        p = self.data_path / filename
        if not p.exists():
            p = Path("data") / filename
        return p

    def load_market_price_data(
        self,
        file_path: Optional[Path] = None,
    ) -> pd.DataFrame:
        """
        加载全市场电价（严格模板）：
        - Excel（xlsx/xls/xlsm）：从第 7 行开始为数据（skiprows=6），第 1 列为时间，第 2 列为电价；
          日前与实时数据存储在同一文件的不同工作表中（表名含「日前」「实时」）。
        - CSV：同样假定从第 7 行开始为数据（skiprows=6），第 1 列为时间，第 2 列为电价；
          若需同时包含日前与实时，建议使用 Excel 多工作表。

        返回长表：datetime, date, time_point(0-23 小时), 日前电价, 实时电价。
        """
        path = Path(file_path) if file_path is not None else self._data_path(self.price_excel)
        if not path.exists():
            raise FileNotFoundError(f"电价文件不存在: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            return self._load_market_csv(path)

        logger.info(f"加载全市场电价: {path}")
        xl = pd.ExcelFile(path)
        day_ahead_list: List[pd.DataFrame] = []
        realtime_list: List[pd.DataFrame] = []

        for sheet_name in xl.sheet_names:
            df = pd.read_excel(
                path,
                sheet_name=sheet_name,
                header=None,
                skiprows=6,
                usecols=[0, 1],
                engine="openpyxl",
            )
            if df is None or df.empty or len(df.columns) < 2:
                continue

            sub = df.copy()
            sub.columns = ["datetime", "price"]
            sub["datetime"] = pd.to_datetime(sub["datetime"], errors="coerce")
            sub["price"] = pd.to_numeric(sub["price"], errors="coerce")
            sub = sub.dropna(subset=["datetime", "price"])
            if sub.empty:
                continue
            if "日前" in sheet_name:
                day_ahead_list.append(sub)
            elif "实时" in sheet_name:
                realtime_list.append(sub)

        if not day_ahead_list:
            raise ValueError(
                f"未在 {path} 中解析出日前电价：请确认存在表名含「日前」的工作表，且数据从第 7 行开始、前两列为时间与电价。"
            )

        da = pd.concat(day_ahead_list, ignore_index=True).drop_duplicates(subset=["datetime"])
        da = da.sort_values("datetime").rename(columns={"price": "日前电价"})
        rt = None
        if realtime_list:
            rt = pd.concat(realtime_list, ignore_index=True).drop_duplicates(subset=["datetime"])
            rt = rt.sort_values("datetime").rename(columns={"price": "实时电价"})

        result = da[["datetime", "日前电价"]].copy()
        result["date"] = result["datetime"].dt.date
        result["time_point"] = result["datetime"].dt.hour
        if rt is not None and not rt.empty:
            result = result.merge(
                rt[["datetime", "实时电价"]],
                on="datetime",
                how="left",
            )
        else:
            result["实时电价"] = np.nan
        result = result.sort_values("datetime").reset_index(drop=True)
        logger.info(f"全市场电价加载完成: {result.shape}, 日期范围 {result['datetime'].min()} ~ {result['datetime'].max()}")
        return result

    def _load_market_csv(self, path: Path) -> pd.DataFrame:
        """严格模板：从第 7 行开始为数据（skiprows=6），第 1 列为时间，第 2 列为电价。"""
        logger.info(f"加载全市场电价 CSV: {path}")
        df = None
        for enc in ("utf-8-sig", "utf-8", "gbk", "gb2312"):
            try:
                df = pd.read_csv(path, encoding=enc, header=None, skiprows=6, usecols=[0, 1])
                break
            except UnicodeDecodeError:
                continue
        if df is None or df.empty or len(df.columns) < 2:
            raise ValueError(f"无法读取 CSV 或文件为空: {path}")

        out = df.copy()
        out.columns = ["datetime", "price"]
        out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
        out["price"] = pd.to_numeric(out["price"], errors="coerce")
        out = out.dropna(subset=["datetime", "price"])
        out["date"] = out["datetime"].dt.date
        out["time_point"] = out["datetime"].dt.hour
        out = out.sort_values("datetime").reset_index(drop=True)
        logger.info(f"CSV 全市场电价加载完成: {out.shape}, {out['datetime'].min()} ~ {out['datetime'].max()}")
        out = out.rename(columns={"price": "日前电价"})
        out["实时电价"] = np.nan
        return out

    def load_energy_raw_data(self, file_path: Optional[Path] = None) -> pd.DataFrame:
        """
        加载 electric_price_raw_data.xlsx 的「汇总数据」sheet。
        列含：日期+具体时段、电价、燃煤/燃气/新能源报价总容量与期望、煤价气价、B类负荷、西电出力、备用、检修、工作日类型、温度湿度等。
        """
        path = file_path or self._data_path(self.energy_excel)
        if not path.exists():
            logger.warning(f"能源原始数据文件不存在: {path}，将仅使用全市场电价")
            return pd.DataFrame()

        logger.info(f"加载能源/电价原始数据: {path} sheet={self.energy_sheet}")
        df = pd.read_excel(path, sheet_name=self.energy_sheet)
        if df.empty:
            return df
        if self.energy_datetime_col not in df.columns:
            # 尝试首列作为时间
            df = df.rename(columns={df.columns[0]: self.energy_datetime_col})
        df[self.energy_datetime_col] = pd.to_datetime(df[self.energy_datetime_col], errors="coerce")
        df = df.dropna(subset=[self.energy_datetime_col])
        logger.info(f"能源数据加载完成: {df.shape}, 列: {list(df.columns)[:15]}...")
        return df

    def load_price_data(self, file_path: Optional[Path] = None) -> pd.DataFrame:
        """
        加载电价数据：以全市场日前/实时为主表，按 datetime 左合并能源原始数据（汇总数据）。
        返回长表含：date, time_point, 日前电价, 实时电价，以及能源表中的数值列（若有）。
        """
        price_df = self.load_market_price_data(file_path)
        energy_df = self.load_energy_raw_data()
        if energy_df.empty:
            return price_df

        # 合并：以 price 的 datetime 为主键，仅合并能源表中的数值列
        datetime_col = self.energy_datetime_col
        energy_df = energy_df.copy()
        energy_df["_datetime"] = pd.to_datetime(energy_df[datetime_col], errors="coerce")
        numeric_cols = [
            c for c in energy_df.columns
            if c not in (datetime_col, "_datetime")
            and pd.api.types.is_numeric_dtype(energy_df[c])
        ]
        if not numeric_cols:
            return price_df
        energy_sub = energy_df[["_datetime"] + numeric_cols].rename(columns={"_datetime": "datetime"})
        merged = price_df.merge(energy_sub, on="datetime", how="left")
        logger.info(f"已合并能源数据，新增 {len(numeric_cols)} 列")
        return merged
