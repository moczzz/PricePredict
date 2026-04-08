#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
电价数据处理主脚本
从 Excel 加载、清洗、聚合电价数据，输出供特征工程使用。
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from loguru import logger

from src.data.price_data_loader import PriceDataLoader
from src.data.price_data_processor import PriceDataProcessor
from src.utils.config import load_config
from src.utils.logger import setup_logger

setup_logger()


def main():
    logger.info("=" * 60)
    logger.info("电价数据处理开始")
    logger.info("=" * 60)

    config_path = project_root / "configs" / "data" / "price_data_config.yaml"
    config = load_config(config_path)
    loader_cfg = config.get("loader", {})
    proc_cfg = config.get("processor", {})
    output_dir = Path(config.get("output_dir", "processed/price_data"))

    loader = PriceDataLoader(loader_cfg)
    processor = PriceDataProcessor(proc_cfg)

    # 加载
    price_long = loader.load_price_data()
    if price_long.empty:
        raise ValueError("未加载到任何电价数据")

    # 清洗（仅对日前/实时电价做缺失与异常值处理）
    price_cleaned = processor.clean_data(price_long)

    # 日聚合：电价用 mean/max/min/std，其余数值列（能源、负荷、气象等）用 mean
    extra_cols = [
        c for c in price_cleaned.columns
        if c not in ("datetime", "date", "time_point", "日前电价", "实时电价")
        and pd.api.types.is_numeric_dtype(price_cleaned[c])
    ]
    daily = processor.to_daily_aggregates(price_cleaned, extra_numeric_columns=extra_cols)

    output_dir.mkdir(parents=True, exist_ok=True)
    price_cleaned.to_parquet(output_dir / "price_cleaned.parquet", index=False)
    daily.to_parquet(output_dir / "price_daily.parquet", index=False)
    logger.info(f"已保存: {output_dir / 'price_cleaned.parquet'}, {output_dir / 'price_daily.parquet'}")

    logger.info("=" * 60)
    logger.info("电价数据处理完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
