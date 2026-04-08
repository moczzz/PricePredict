#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证企业特征工程结果是否正确
"""
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger

project_root = Path(__file__).resolve().parent.parent.parent
logger.add(project_root / "logs/load_predict.log", rotation="10 MB", level="INFO")

def verify_lag_features():
    """验证滞后特征是否正确"""
    logger.info("=" * 60)
    logger.info("验证滞后特征")
    logger.info("=" * 60)
    
    # 加载数据
    df = pd.read_parquet(project_root / 'processed/features_engineered/load/company_features.parquet')
    company = df['company'].unique()[0]
    company_df = df[df['company'] == company].sort_values(['datetime', 'time_point']).reset_index(drop=True)
    
    logger.info(f"测试企业: {company}")
    logger.info(f"总记录数: {len(company_df)}")
    
    # 检查滞后特征逻辑
    # lag_1d应该是96条记录前的load值（1天前同一时段）
    # lag_7d应该是96*7=672条记录前的load值（7天前同一时段）
    
    errors = []
    
    # 检查lag_1d（从第97条记录开始应该有值）
    for i in range(96, min(200, len(company_df))):
        expected_load = company_df.iloc[i - 96]['load']
        actual_lag = company_df.iloc[i]['lag_1d']
        
        if pd.notna(actual_lag):
            diff = abs(expected_load - actual_lag)
            if diff > 0.001:  # 允许小的浮点误差
                errors.append(f"记录{i}: lag_1d不匹配，期望{expected_load:.4f}，实际{actual_lag:.4f}")
    
    if errors:
        logger.warning(f"发现 {len(errors)} 个滞后特征错误（前10个）:")
        for err in errors[:10]:
            logger.warning(f"  {err}")
    else:
        logger.info("✓ lag_1d特征验证通过")
    
    # 检查lag_7d（从第673条记录开始应该有值）
    errors_7d = []
    for i in range(672, min(800, len(company_df))):
        expected_load = company_df.iloc[i - 672]['load']
        actual_lag = company_df.iloc[i]['lag_7d']
        
        if pd.notna(actual_lag):
            diff = abs(expected_load - actual_lag)
            if diff > 0.001:
                errors_7d.append(f"记录{i}: lag_7d不匹配，期望{expected_load:.4f}，实际{actual_lag:.4f}")
    
    if errors_7d:
        logger.warning(f"发现 {len(errors_7d)} 个lag_7d错误（前10个）:")
        for err in errors_7d[:10]:
            logger.warning(f"  {err}")
    else:
        logger.info("✓ lag_7d特征验证通过")
    
    # 显示一些示例
    logger.info("\n滞后特征示例:")
    for i in [96, 192, 288]:
        if i < len(company_df):
            logger.info(f"\n记录 {i}:")
            logger.info(f"  datetime: {company_df.iloc[i]['datetime']}")
            logger.info(f"  load: {company_df.iloc[i]['load']:.4f}")
            lag_val = f"{company_df.iloc[i]['lag_1d']:.4f}" if pd.notna(company_df.iloc[i]['lag_1d']) else 'NaN'
            logger.info(f"  lag_1d: {lag_val}")
            logger.info(f"  期望值（96条前）: {company_df.iloc[i-96]['load']:.4f}")
            if pd.notna(company_df.iloc[i]['lag_1d']):
                match = "✓" if abs(company_df.iloc[i]['lag_1d'] - company_df.iloc[i-96]['load']) < 0.001 else "✗"
                logger.info(f"  匹配: {match}")

def verify_rolling_features():
    """验证滚动特征是否正确"""
    logger.info("\n" + "=" * 60)
    logger.info("验证滚动特征")
    logger.info("=" * 60)
    
    # 加载数据
    df = pd.read_parquet(project_root / 'processed/features_engineered/load/company_features.parquet')
    company = df['company'].unique()[0]
    company_df = df[df['company'] == company].sort_values(['datetime', 'time_point']).reset_index(drop=True)
    
    # 选择一个有足够历史数据的日期
    dates = sorted(company_df['date'].unique())
    test_date = dates[20]  # 选择第20个日期
    
    logger.info(f"测试日期: {test_date}")
    
    date_df = company_df[company_df['date'] == test_date].sort_values('time_point')
    logger.info(f"该日期有 {len(date_df)} 个时段")
    
    # 验证rolling_mean_7d
    # 对于每个时段，rolling_mean_7d应该是前7天同一时段的load均值
    errors = []
    
    for idx, row in date_df.head(10).iterrows():  # 只检查前10个时段
        time_point = row['time_point']
        current_datetime = row['datetime']
        
        # 获取前7天同一时段的数据
        prev_7d_start = current_datetime - pd.Timedelta(days=7)
        prev_7d_data = company_df[
            (company_df['datetime'] >= prev_7d_start) & 
            (company_df['datetime'] < current_datetime) &
            (company_df['time_point'] == time_point)
        ]
        
        if len(prev_7d_data) > 0:
            manual_mean = prev_7d_data['load'].mean()
            feature_mean = row['rolling_mean_7d']
            
            diff = abs(manual_mean - feature_mean)
            if diff > 0.01:  # 允许稍大的误差（因为滚动窗口可能有边界情况）
                errors.append(f"时段{time_point}: rolling_mean_7d不匹配，手动计算{manual_mean:.4f}，特征值{feature_mean:.4f}")
    
    if errors:
        logger.warning(f"发现 {len(errors)} 个滚动特征错误:")
        for err in errors[:5]:
            logger.warning(f"  {err}")
    else:
        logger.info("✓ rolling_mean_7d特征验证通过（前10个时段）")
    
    # 显示示例
    logger.info("\n滚动特征示例（第一个时段）:")
    first_row = date_df.iloc[0]
    logger.info(f"  时段: {first_row['time_point']}")
    logger.info(f"  datetime: {first_row['datetime']}")
    logger.info(f"  load: {first_row['load']:.4f}")
    logger.info(f"  rolling_mean_7d: {first_row['rolling_mean_7d']:.4f}")
    logger.info(f"  rolling_std_7d: {first_row['rolling_std_7d']:.4f}")
    logger.info(f"  rolling_max_7d: {first_row['rolling_max_7d']:.4f}")
    logger.info(f"  rolling_min_7d: {first_row['rolling_min_7d']:.4f}")

def verify_time_features():
    """验证时间特征是否正确"""
    logger.info("\n" + "=" * 60)
    logger.info("验证时间特征")
    logger.info("=" * 60)
    
    # 加载数据
    df = pd.read_parquet(project_root / 'processed/features_engineered/load/company_features.parquet')
    company = df['company'].unique()[0]
    company_df = df[df['company'] == company].sort_values(['datetime', 'time_point']).reset_index(drop=True)
    
    errors = []
    
    # 检查时间特征逻辑
    for idx, row in company_df.head(100).iterrows():
        dt = pd.to_datetime(row['datetime'])
        
        # 检查year
        if row['year'] != dt.year:
            errors.append(f"记录{idx}: year不匹配，期望{dt.year}，实际{row['year']}")
        
        # 检查month
        if row['month'] != dt.month:
            errors.append(f"记录{idx}: month不匹配，期望{dt.month}，实际{row['month']}")
        
        # 检查weekday
        expected_weekday = dt.dayofweek  # 0=Monday, 6=Sunday
        if row['weekday'] != expected_weekday:
            errors.append(f"记录{idx}: weekday不匹配，期望{expected_weekday}，实际{row['weekday']}")
        
        # 检查is_weekend
        expected_is_weekend = 1 if expected_weekday >= 5 else 0
        if row['is_weekend'] != expected_is_weekend:
            errors.append(f"记录{idx}: is_weekend不匹配，期望{expected_is_weekend}，实际{row['is_weekend']}")
        
        # 检查hour（从time_point计算）
        if 'time_point' in row:
            expected_hour = int(row['time_point']) // 4
            if row['hour'] != expected_hour:
                errors.append(f"记录{idx}: hour不匹配，期望{expected_hour}，实际{row['hour']}")
    
    if errors:
        logger.warning(f"发现 {len(errors)} 个时间特征错误（前10个）:")
        for err in errors[:10]:
            logger.warning(f"  {err}")
    else:
        logger.info("✓ 时间特征验证通过（前100条记录）")
    
    # 显示示例
    logger.info("\n时间特征示例（第一条记录）:")
    first_row = company_df.iloc[0]
    dt = pd.to_datetime(first_row['datetime'])
    logger.info(f"  datetime: {first_row['datetime']}")
    logger.info(f"  year: {first_row['year']} (期望: {dt.year}) {'✓' if first_row['year'] == dt.year else '✗'}")
    logger.info(f"  month: {first_row['month']} (期望: {dt.month}) {'✓' if first_row['month'] == dt.month else '✗'}")
    logger.info(f"  weekday: {first_row['weekday']} (期望: {dt.dayofweek}) {'✓' if first_row['weekday'] == dt.dayofweek else '✗'}")
    logger.info(f"  is_weekend: {first_row['is_weekend']} (期望: {1 if dt.dayofweek >= 5 else 0}) {'✓' if first_row['is_weekend'] == (1 if dt.dayofweek >= 5 else 0) else '✗'}")

if __name__ == "__main__":
    verify_time_features()
    verify_lag_features()
    verify_rolling_features()
    
    logger.info("\n" + "=" * 60)
    logger.info("验证完成")
    logger.info("=" * 60)
