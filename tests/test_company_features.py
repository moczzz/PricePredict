#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试企业特征工程结果
"""
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger

project_root = Path(__file__).resolve().parent.parent
# 设置日志
logger.add(project_root / "logs/load_predict.log", rotation="10 MB", level="INFO")

def test_company_features():
    """测试企业特征工程结果"""
    logger.info("=" * 60)
    logger.info("测试企业特征工程结果")
    logger.info("=" * 60)
    
    # 1. 加载企业特征数据
    logger.info("\n步骤1: 加载企业特征数据")
    features_path = project_root / 'processed/features_engineered/load/company_features.parquet'
    df = pd.read_parquet(features_path)
    
    logger.info(f"数据形状: {df.shape}")
    logger.info(f"列名: {list(df.columns)}")
    logger.info(f"企业数量: {df['company'].nunique() if 'company' in df.columns else 'N/A'}")
    
    # 2. 选择一家企业进行测试
    if 'company' in df.columns:
        companies = df['company'].unique()
        test_company = companies[0]  # 选择第一家
        logger.info(f"\n步骤2: 选择测试企业: {test_company}")
        
        company_df = df[df['company'] == test_company].copy()
        logger.info(f"该企业数据量: {len(company_df)} 条记录")
        
        # 3. 检查基本数据完整性
        logger.info("\n步骤3: 检查基本数据完整性")
        logger.info(f"时间范围: {company_df['datetime'].min()} 至 {company_df['datetime'].max()}")
        logger.info(f"日期数量: {company_df['date'].nunique()}")
        logger.info(f"时段数量: {company_df['time_point'].nunique() if 'time_point' in company_df.columns else 'N/A'}")
        
        # 4. 检查时间特征
        logger.info("\n步骤4: 检查时间特征")
        time_features = ['year', 'month', 'day', 'weekday', 'is_weekend', 'day_of_year', 
                        'week_of_year', 'is_holiday', 'season', 'hour', 'minute', 
                        'peak_valley_flat', 'is_workday']
        
        for feat in time_features:
            if feat in company_df.columns:
                logger.info(f"  {feat}: 范围 {company_df[feat].min()} - {company_df[feat].max()}, "
                           f"缺失值 {company_df[feat].isna().sum()}")
        
        # 检查时间特征逻辑
        sample = company_df.iloc[0]
        logger.info(f"\n样本数据（第一条记录）:")
        logger.info(f"  datetime: {sample['datetime']}")
        logger.info(f"  date: {sample['date']}")
        if 'time_point' in company_df.columns:
            logger.info(f"  time_point: {sample['time_point']}")
        logger.info(f"  year: {sample.get('year', 'N/A')}")
        logger.info(f"  month: {sample.get('month', 'N/A')}")
        logger.info(f"  weekday: {sample.get('weekday', 'N/A')} (0=Monday, 6=Sunday)")
        logger.info(f"  is_weekend: {sample.get('is_weekend', 'N/A')}")
        logger.info(f"  is_holiday: {sample.get('is_holiday', 'N/A')}")
        logger.info(f"  season: {sample.get('season', 'N/A')} (1=春, 2=夏, 3=秋, 4=冬)")
        logger.info(f"  peak_valley_flat: {sample.get('peak_valley_flat', 'N/A')} (0=谷, 1=平, 2=峰)")
        
        # 5. 检查滞后特征
        logger.info("\n步骤5: 检查滞后特征")
        lag_features = [col for col in company_df.columns if col.startswith('lag_')]
        logger.info(f"滞后特征: {lag_features}")
        
        for lag_feat in lag_features:
            missing_rate = company_df[lag_feat].isna().sum() / len(company_df)
            logger.info(f"  {lag_feat}: 缺失率 {missing_rate:.2%}, "
                       f"非空值范围 {company_df[lag_feat].dropna().min():.2f} - "
                       f"{company_df[lag_feat].dropna().max():.2f}")
        
        # 验证滞后特征是否正确（检查前几条记录）
        logger.info("\n验证滞后特征逻辑（前5条记录）:")
        sample_df = company_df.head(5).copy()
        for idx, row in sample_df.iterrows():
            logger.info(f"\n  记录 {idx}:")
            logger.info(f"    datetime: {row['datetime']}, load: {row['load']:.2f}")
            if 'lag_1d' in company_df.columns:
                lag_1d_val = f"{row['lag_1d']:.2f}" if pd.notna(row['lag_1d']) else 'NaN'
                logger.info(f"    lag_1d: {lag_1d_val}")
            if 'lag_7d' in company_df.columns:
                lag_7d_val = f"{row['lag_7d']:.2f}" if pd.notna(row['lag_7d']) else 'NaN'
                logger.info(f"    lag_7d: {lag_7d_val}")
        
        # 6. 检查滚动特征
        logger.info("\n步骤6: 检查滚动特征")
        rolling_features = [col for col in company_df.columns if col.startswith('rolling_')]
        logger.info(f"滚动特征: {rolling_features}")
        
        for roll_feat in rolling_features:
            missing_rate = company_df[roll_feat].isna().sum() / len(company_df)
            logger.info(f"  {roll_feat}: 缺失率 {missing_rate:.2%}, "
                       f"非空值范围 {company_df[roll_feat].dropna().min():.2f} - "
                       f"{company_df[roll_feat].dropna().max():.2f}")
        
        # 验证滚动特征逻辑（检查某一天的96个时段）
        if 'date' in company_df.columns:
            test_date = company_df['date'].unique()[10]  # 选择第10个日期
            date_df = company_df[company_df['date'] == test_date].sort_values('time_point')
            logger.info(f"\n验证滚动特征逻辑（日期: {test_date}）:")
            logger.info(f"  该日期有 {len(date_df)} 个时段")
            if 'rolling_mean_7d' in company_df.columns:
                logger.info(f"  rolling_mean_7d 范围: {date_df['rolling_mean_7d'].min():.2f} - "
                           f"{date_df['rolling_mean_7d'].max():.2f}")
                logger.info(f"  rolling_mean_7d 均值: {date_df['rolling_mean_7d'].mean():.2f}")
                logger.info(f"  当日load均值: {date_df['load'].mean():.2f}")
        
        # 7. 检查企业类型特征
        logger.info("\n步骤7: 检查企业类型特征")
        if 'company_type' in company_df.columns:
            logger.info(f"  企业类型: {company_df['company_type'].unique()}")
            logger.info(f"  企业类型分布: {company_df['company_type'].value_counts().to_dict()}")
        else:
            logger.warning("  未找到company_type特征")
        
        # 8. 检查气温特征
        logger.info("\n步骤8: 检查气温特征")
        temp_features = [col for col in company_df.columns if 'temp' in col.lower()]
        if temp_features:
            logger.info(f"  气温特征: {temp_features}")
            for temp_feat in temp_features:
                missing_rate = company_df[temp_feat].isna().sum() / len(company_df)
                logger.info(f"    {temp_feat}: 缺失率 {missing_rate:.2%}")
        else:
            logger.info("  未找到气温特征（可能数据未匹配成功）")
        
        # 9. 检查目标变量
        logger.info("\n步骤9: 检查目标变量")
        logger.info(f"  load: 范围 {company_df['load'].min():.2f} - {company_df['load'].max():.2f}")
        logger.info(f"  load: 均值 {company_df['load'].mean():.2f}, 标准差 {company_df['load'].std():.2f}")
        logger.info(f"  load: 缺失值 {company_df['load'].isna().sum()}")
        
        # 10. 保存测试结果摘要
        logger.info("\n步骤10: 生成测试摘要")
        summary = {
            '企业名称': test_company,
            '数据量': len(company_df),
            '时间范围': f"{company_df['datetime'].min()} 至 {company_df['datetime'].max()}",
            '日期数量': company_df['date'].nunique(),
            '特征总数': len(company_df.columns),
            '时间特征数': len([f for f in time_features if f in company_df.columns]),
            '滞后特征数': len(lag_features),
            '滚动特征数': len(rolling_features),
            '气温特征数': len(temp_features),
            '目标变量缺失率': f"{company_df['load'].isna().sum() / len(company_df):.2%}",
        }
        
        logger.info("\n测试摘要:")
        for key, value in summary.items():
            logger.info(f"  {key}: {value}")
        
        # 保存详细测试结果
        output_dir = project_root / 'outputs/metrics/load'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存该企业的特征数据样本（前100条）
        sample_output = output_dir / f'company_{test_company}_sample_features.csv'
        company_df.head(100).to_csv(sample_output, index=False, encoding='utf-8-sig')
        logger.info(f"\n企业特征样本已保存: {sample_output}")
        
        # 保存统计摘要
        summary_df = pd.DataFrame([summary])
        summary_output = output_dir / f'company_{test_company}_feature_summary.csv'
        summary_df.to_csv(summary_output, index=False, encoding='utf-8-sig')
        logger.info(f"测试摘要已保存: {summary_output}")
        
        logger.info("\n" + "=" * 60)
        logger.info("测试完成")
        logger.info("=" * 60)
        
        return company_df, summary
    
    else:
        logger.error("数据中未找到company列")
        return None, None

if __name__ == "__main__":
    test_company_features()
