#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
特征分析脚本
分析企业和全市场特征，生成分析报告
"""
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from loguru import logger
from src.features import LoadFeatureAnalyzer
from src.utils.logger import setup_logger
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置日志
setup_logger()


def analyze_market_features():
    """分析全市场特征"""
    logger.info("=" * 60)
    logger.info("分析全市场特征")
    logger.info("=" * 60)
    
    # 加载数据
    features_path = Path('processed/features_engineered/load/market_features.parquet')
    logger.info(f"加载数据: {features_path}")
    df = pd.read_parquet(features_path)
    logger.info(f"数据形状: {df.shape}")
    
    # 创建分析器
    analyzer = LoadFeatureAnalyzer()
    
    # 1. 基本统计信息
    logger.info("\n步骤1: 基本统计信息分析")
    stats = analyzer.analyze_basic_statistics(df, target_column='load')
    
    # 2. 时间模式分析
    logger.info("\n步骤2: 时间模式分析")
    temporal = analyzer.analyze_temporal_patterns(df, target_column='load', time_column='datetime')
    
    # 3. 特征相关性分析
    logger.info("\n步骤3: 特征相关性分析")
    # 选择数值特征
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = [f for f in numeric_features if f != 'load' and not f.startswith('load_t')]
    
    # 只分析前30个特征（避免矩阵太大）
    if len(numeric_features) > 30:
        # 选择与目标变量相关性较高的特征
        correlations = df[numeric_features + ['load']].corr()['load'].abs().sort_values(ascending=False)
        numeric_features = correlations.index[1:31].tolist()  # 排除load本身
    
    correlation_matrix = analyzer.analyze_feature_correlation(
        df,
        target_column='load',
        feature_columns=numeric_features
    )
    
    # 4. 保存结果
    output_dir = Path('outputs/metrics/load/market_analysis')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存统计信息
    pd.DataFrame([stats]).to_csv(output_dir / 'basic_statistics.csv', index=False, encoding='utf-8-sig')
    logger.info(f"基本统计信息已保存: {output_dir / 'basic_statistics.csv'}")
    
    # 保存时间模式
    if 'hourly' in temporal:
        temporal['hourly'].to_csv(output_dir / 'hourly_patterns.csv', index=False, encoding='utf-8-sig')
        logger.info(f"小时模式已保存: {output_dir / 'hourly_patterns.csv'}")
    if 'weekday' in temporal:
        temporal['weekday'].to_csv(output_dir / 'weekday_patterns.csv', index=False, encoding='utf-8-sig')
        logger.info(f"星期模式已保存: {output_dir / 'weekday_patterns.csv'}")
    if 'monthly' in temporal:
        temporal['monthly'].to_csv(output_dir / 'monthly_patterns.csv', index=False, encoding='utf-8-sig')
        logger.info(f"月份模式已保存: {output_dir / 'monthly_patterns.csv'}")
    
    # 保存相关性矩阵
    correlation_matrix.to_csv(output_dir / 'correlation_matrix.csv', encoding='utf-8-sig')
    logger.info(f"相关性矩阵已保存: {output_dir / 'correlation_matrix.csv'}")
    
    # 5. 可视化
    logger.info("\n步骤4: 生成可视化图表")
    vis_dir = output_dir / 'visualizations'
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    # 数据分布可视化
    try:
        analyzer.visualize_distribution(
            df,
            target_column='load',
            save_path=str(vis_dir / 'load_distribution.png')
        )
    except Exception as e:
        logger.warning(f"分布可视化失败: {e}")
    
    # 相关性热力图
    try:
        plt.figure(figsize=(20, 16))
        sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('特征相关性热力图', fontsize=16, pad=20)
        plt.tight_layout()
        plt.savefig(vis_dir / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"相关性热力图已保存: {vis_dir / 'correlation_heatmap.png'}")
    except Exception as e:
        logger.warning(f"相关性热力图生成失败: {e}")
    
    # 时间模式可视化
    try:
        if 'hourly' in temporal and len(temporal['hourly']) > 0:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # 小时模式
            axes[0, 0].plot(temporal['hourly']['hour'], temporal['hourly']['mean'])
            axes[0, 0].set_title('负荷小时模式')
            axes[0, 0].set_xlabel('小时')
            axes[0, 0].set_ylabel('平均负荷')
            axes[0, 0].grid(True)
            
            # 星期模式
            if 'weekday' in temporal and len(temporal['weekday']) > 0:
                axes[0, 1].bar(temporal['weekday']['weekday'], temporal['weekday']['mean'])
                axes[0, 1].set_title('负荷星期模式')
                axes[0, 1].set_xlabel('星期（0=周一）')
                axes[0, 1].set_ylabel('平均负荷')
                axes[0, 1].grid(True)
            
            # 月份模式
            if 'monthly' in temporal and len(temporal['monthly']) > 0:
                axes[1, 0].bar(temporal['monthly']['month'], temporal['monthly']['mean'])
                axes[1, 0].set_title('负荷月份模式')
                axes[1, 0].set_xlabel('月份')
                axes[1, 0].set_ylabel('平均负荷')
                axes[1, 0].grid(True)
            
            # 特征与目标变量的相关性
            if len(correlation_matrix) > 0:
                target_corr = correlation_matrix['load'].drop('load').sort_values(ascending=False).head(20)
                axes[1, 1].barh(range(len(target_corr)), target_corr.values)
                axes[1, 1].set_yticks(range(len(target_corr)))
                axes[1, 1].set_yticklabels(target_corr.index, fontsize=8)
                axes[1, 1].set_title('Top 20 特征相关性')
                axes[1, 1].set_xlabel('与负荷的相关性')
                axes[1, 1].grid(True, axis='x')
            
            plt.tight_layout()
            plt.savefig(vis_dir / 'temporal_patterns.png', dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"时间模式图表已保存: {vis_dir / 'temporal_patterns.png'}")
    except Exception as e:
        logger.warning(f"时间模式可视化失败: {e}")
    
    logger.info("\n全市场特征分析完成")
    return stats, temporal, correlation_matrix


def analyze_company_features():
    """分析企业特征"""
    logger.info("\n" + "=" * 60)
    logger.info("分析企业特征")
    logger.info("=" * 60)
    
    # 加载数据（使用样本进行分析，因为数据量太大）
    features_path = Path('processed/features_engineered/load/company_features.parquet')
    logger.info(f"加载数据: {features_path}")
    
    # 由于企业数据量很大，使用采样分析
    logger.info("企业数据量较大，使用采样进行分析...")
    df_full = pd.read_parquet(features_path)
    
    # 随机采样10%的数据进行分析
    sample_size = min(1000000, len(df_full) // 10)
    df = df_full.sample(n=sample_size, random_state=42)
    logger.info(f"采样数据量: {len(df)} 条记录（原始数据: {len(df_full)} 条）")
    
    # 创建分析器
    analyzer = LoadFeatureAnalyzer()
    
    # 1. 基本统计信息
    logger.info("\n步骤1: 基本统计信息分析")
    stats = analyzer.analyze_basic_statistics(df, target_column='load')
    
    # 2. 企业模式分析
    logger.info("\n步骤2: 企业模式分析")
    company_stats = analyzer.analyze_company_patterns(df, target_column='load', company_column='company')
    
    # 3. 时间模式分析（使用采样数据）
    logger.info("\n步骤3: 时间模式分析")
    temporal = analyzer.analyze_temporal_patterns(df, target_column='load', time_column='datetime')
    
    # 4. 特征相关性分析（使用采样数据）
    logger.info("\n步骤4: 特征相关性分析")
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = [f for f in numeric_features if f != 'load' and not f.startswith('load_t')]
    
    # 只分析前30个特征
    if len(numeric_features) > 30:
        correlations = df[numeric_features + ['load']].corr()['load'].abs().sort_values(ascending=False)
        numeric_features = correlations.index[1:31].tolist()
    
    correlation_matrix = analyzer.analyze_feature_correlation(
        df,
        target_column='load',
        feature_columns=numeric_features
    )
    
    # 5. 保存结果
    output_dir = Path('outputs/metrics/load/company_analysis')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存统计信息
    pd.DataFrame([stats]).to_csv(output_dir / 'basic_statistics.csv', index=False, encoding='utf-8-sig')
    logger.info(f"基本统计信息已保存: {output_dir / 'basic_statistics.csv'}")
    
    # 保存企业统计
    company_stats.to_csv(output_dir / 'company_statistics.csv', index=False, encoding='utf-8-sig')
    logger.info(f"企业统计信息已保存: {output_dir / 'company_statistics.csv'}")
    logger.info(f"  企业数量: {len(company_stats)}")
    logger.info(f"  平均负荷范围: {company_stats['mean'].min():.2f} - {company_stats['mean'].max():.2f}")
    
    # 保存时间模式
    if 'hourly' in temporal:
        temporal['hourly'].to_csv(output_dir / 'hourly_patterns.csv', index=False, encoding='utf-8-sig')
    if 'weekday' in temporal:
        temporal['weekday'].to_csv(output_dir / 'weekday_patterns.csv', index=False, encoding='utf-8-sig')
    if 'monthly' in temporal:
        temporal['monthly'].to_csv(output_dir / 'monthly_patterns.csv', index=False, encoding='utf-8-sig')
    
    # 保存相关性矩阵
    correlation_matrix.to_csv(output_dir / 'correlation_matrix.csv', encoding='utf-8-sig')
    logger.info(f"相关性矩阵已保存: {output_dir / 'correlation_matrix.csv'}")
    
    # 6. 可视化
    logger.info("\n步骤5: 生成可视化图表")
    vis_dir = output_dir / 'visualizations'
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    # 数据分布可视化
    try:
        analyzer.visualize_distribution(
            df,
            target_column='load',
            save_path=str(vis_dir / 'load_distribution.png')
        )
    except Exception as e:
        logger.warning(f"分布可视化失败: {e}")
    
    # 企业负荷分布
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 企业负荷均值分布
        axes[0, 0].hist(company_stats['mean'], bins=50, edgecolor='black')
        axes[0, 0].set_title('企业平均负荷分布')
        axes[0, 0].set_xlabel('平均负荷')
        axes[0, 0].set_ylabel('企业数量')
        axes[0, 0].grid(True)
        
        # 企业负荷标准差分布
        axes[0, 1].hist(company_stats['std'], bins=50, edgecolor='black')
        axes[0, 1].set_title('企业负荷标准差分布')
        axes[0, 1].set_xlabel('标准差')
        axes[0, 1].set_ylabel('企业数量')
        axes[0, 1].grid(True)
        
        # Top 20 企业（按平均负荷）
        top_companies = company_stats.nlargest(20, 'mean')
        axes[1, 0].barh(range(len(top_companies)), top_companies['mean'].values)
        axes[1, 0].set_yticks(range(len(top_companies)))
        axes[1, 0].set_yticklabels([name[:30] + '...' if len(name) > 30 else name 
                                    for name in top_companies['company']], fontsize=8)
        axes[1, 0].set_title('Top 20 企业（按平均负荷）')
        axes[1, 0].set_xlabel('平均负荷')
        axes[1, 0].grid(True, axis='x')
        
        # 特征相关性
        if len(correlation_matrix) > 0:
            target_corr = correlation_matrix['load'].drop('load').sort_values(ascending=False).head(20)
            axes[1, 1].barh(range(len(target_corr)), target_corr.values)
            axes[1, 1].set_yticks(range(len(target_corr)))
            axes[1, 1].set_yticklabels(target_corr.index, fontsize=8)
            axes[1, 1].set_title('Top 20 特征相关性')
            axes[1, 1].set_xlabel('与负荷的相关性')
            axes[1, 1].grid(True, axis='x')
        
        plt.tight_layout()
        plt.savefig(vis_dir / 'company_patterns.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"企业模式图表已保存: {vis_dir / 'company_patterns.png'}")
    except Exception as e:
        logger.warning(f"企业模式可视化失败: {e}")
    
    logger.info("\n企业特征分析完成")
    return stats, company_stats, temporal, correlation_matrix


def generate_analysis_summary():
    """生成分析摘要报告"""
    logger.info("\n" + "=" * 60)
    logger.info("生成分析摘要报告")
    logger.info("=" * 60)
    
    summary = []
    
    # 全市场分析摘要
    try:
        market_stats = pd.read_csv('outputs/metrics/load/market_analysis/basic_statistics.csv')
        summary.append("=" * 60)
        summary.append("全市场特征分析摘要")
        summary.append("=" * 60)
        summary.append(f"数据量: {market_stats['count'].iloc[0]:,.0f} 条记录")
        summary.append(f"平均负荷: {market_stats['mean'].iloc[0]:,.2f}")
        summary.append(f"标准差: {market_stats['std'].iloc[0]:,.2f}")
        summary.append(f"最小值: {market_stats['min'].iloc[0]:,.2f}")
        summary.append(f"最大值: {market_stats['max'].iloc[0]:,.2f}")
        summary.append("")
    except Exception as e:
        logger.warning(f"读取全市场统计信息失败: {e}")
    
    # 企业分析摘要
    try:
        company_stats = pd.read_csv('outputs/metrics/load/company_analysis/basic_statistics.csv')
        company_detail = pd.read_csv('outputs/metrics/load/company_analysis/company_statistics.csv')
        summary.append("=" * 60)
        summary.append("企业特征分析摘要")
        summary.append("=" * 60)
        summary.append(f"企业数量: {len(company_detail)}")
        summary.append(f"数据量: {company_stats['count'].iloc[0]:,.0f} 条记录（采样）")
        summary.append(f"平均负荷: {company_stats['mean'].iloc[0]:,.2f}")
        summary.append(f"标准差: {company_stats['std'].iloc[0]:,.2f}")
        summary.append(f"企业平均负荷范围: {company_detail['mean'].min():.2f} - {company_detail['mean'].max():.2f}")
        summary.append("")
    except Exception as e:
        logger.warning(f"读取企业统计信息失败: {e}")
    
    # 保存摘要
    summary_text = "\n".join(summary)
    summary_path = Path('outputs/metrics/load/analysis_summary.txt')
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text)
    
    logger.info(f"分析摘要已保存: {summary_path}")
    print("\n" + summary_text)


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("特征分析开始")
    logger.info("=" * 60)
    
    # 1. 分析全市场特征
    analyze_market_features()
    
    # 2. 分析企业特征
    analyze_company_features()
    
    # 3. 生成分析摘要
    generate_analysis_summary()
    
    logger.info("\n" + "=" * 60)
    logger.info("特征分析完成")
    logger.info("=" * 60)
    logger.info("分析结果保存在:")
    logger.info("  - 全市场分析: outputs/metrics/load/market_analysis/")
    logger.info("  - 企业分析: outputs/metrics/load/company_analysis/")
    logger.info("  - 分析摘要: outputs/metrics/load/analysis_summary.txt")


if __name__ == "__main__":
    main()
