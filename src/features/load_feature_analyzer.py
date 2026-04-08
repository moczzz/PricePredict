"""
负荷特征分析器
负责特征分析、相关性分析、特征重要性分析等
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from loguru import logger
import matplotlib.pyplot as plt
import seaborn as sns


class LoadFeatureAnalyzer:
    """负荷特征分析器"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化特征分析器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.output_dir = self.config.get('output_dir', 'outputs/visualizations')
        
    def analyze_basic_statistics(self, df: pd.DataFrame, 
                                target_column: str = 'load') -> Dict:
        """
        分析基本统计信息
        
        Args:
            df: 数据DataFrame
            target_column: 目标列名
            
        Returns:
            统计信息字典
        """
        logger.info("分析基本统计信息")
        
        stats = {
            'count': df[target_column].count(),
            'mean': df[target_column].mean(),
            'std': df[target_column].std(),
            'min': df[target_column].min(),
            'max': df[target_column].max(),
            'median': df[target_column].median(),
            'q25': df[target_column].quantile(0.25),
            'q75': df[target_column].quantile(0.75),
            'skewness': df[target_column].skew(),
            'kurtosis': df[target_column].kurtosis(),
        }
        
        logger.info(f"统计信息: {stats}")
        return stats
    
    def analyze_temporal_patterns(self, 
                                 df: pd.DataFrame,
                                 target_column: str = 'load',
                                 time_column: str = 'datetime') -> pd.DataFrame:
        """
        分析时间模式（按小时、星期、月份等）
        
        Args:
            df: 数据DataFrame
            target_column: 目标列名
            time_column: 时间列名
            
        Returns:
            时间模式分析结果DataFrame
        """
        logger.info("分析时间模式")
        
        if time_column not in df.columns:
            logger.warning(f"时间列 {time_column} 不存在")
            return pd.DataFrame()
        
        df = df.copy()
        df[time_column] = pd.to_datetime(df[time_column])
        
        # 按小时分析
        df['hour'] = df[time_column].dt.hour
        hourly_stats = df.groupby('hour')[target_column].agg(['mean', 'std', 'min', 'max']).reset_index()
        
        # 按星期分析
        df['weekday'] = df[time_column].dt.dayofweek
        weekday_stats = df.groupby('weekday')[target_column].agg(['mean', 'std']).reset_index()
        
        # 按月份分析
        df['month'] = df[time_column].dt.month
        monthly_stats = df.groupby('month')[target_column].agg(['mean', 'std']).reset_index()
        
        return {
            'hourly': hourly_stats,
            'weekday': weekday_stats,
            'monthly': monthly_stats
        }
    
    def analyze_company_patterns(self,
                                df: pd.DataFrame,
                                target_column: str = 'load',
                                company_column: str = 'company') -> pd.DataFrame:
        """
        分析企业用电模式
        
        Args:
            df: 数据DataFrame
            target_column: 目标列名
            company_column: 企业列名
            
        Returns:
            企业模式分析结果DataFrame
        """
        logger.info("分析企业用电模式")
        
        if company_column not in df.columns:
            logger.warning(f"企业列 {company_column} 不存在")
            return pd.DataFrame()
        
        company_stats = df.groupby(company_column)[target_column].agg([
            'count', 'mean', 'std', 'min', 'max', 'median'
        ]).reset_index()
        
        return company_stats
    
    def analyze_feature_correlation(self,
                                   df: pd.DataFrame,
                                   target_column: str = 'load',
                                   feature_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        分析特征相关性
        
        Args:
            df: 数据DataFrame
            target_column: 目标列名
            feature_columns: 特征列列表，如果为None则自动选择数值列
            
        Returns:
            相关性矩阵DataFrame
        """
        logger.info("分析特征相关性")
        
        if feature_columns is None:
            # 自动选择数值列
            feature_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            feature_columns = [col for col in feature_columns if col != target_column]
        
        # 计算相关性
        correlation_matrix = df[[target_column] + feature_columns].corr()
        
        return correlation_matrix
    
    def visualize_distribution(self,
                              df: pd.DataFrame,
                              target_column: str = 'load',
                              save_path: Optional[str] = None):
        """
        可视化数据分布
        
        Args:
            df: 数据DataFrame
            target_column: 目标列名
            save_path: 保存路径
        """
        logger.info("可视化数据分布")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. 直方图
        axes[0, 0].hist(df[target_column].dropna(), bins=50, edgecolor='black')
        axes[0, 0].set_title('负荷分布直方图')
        axes[0, 0].set_xlabel('负荷值')
        axes[0, 0].set_ylabel('频数')
        
        # 2. 箱线图
        axes[0, 1].boxplot(df[target_column].dropna())
        axes[0, 1].set_title('负荷箱线图')
        axes[0, 1].set_ylabel('负荷值')
        
        # 3. 时间序列图（如果有时间列）
        if 'datetime' in df.columns:
            sample_df = df.sample(min(1000, len(df)))
            axes[1, 0].plot(sample_df['datetime'], sample_df[target_column])
            axes[1, 0].set_title('负荷时间序列（样本）')
            axes[1, 0].set_xlabel('时间')
            axes[1, 0].set_ylabel('负荷值')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. Q-Q图
        from scipy import stats
        stats.probplot(df[target_column].dropna(), dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q图（正态性检验）')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"图表已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()
