"""
负荷数据处理器
负责数据清洗、缺失值处理、异常值检测等
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from loguru import logger
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class LoadDataProcessor:
    """负荷数据处理器"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化数据处理器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.missing_threshold = self.config.get('missing_threshold', 0.5)
        self.outlier_method = self.config.get('outlier_method', '3sigma')  # '3sigma' or 'isolation_forest'
        
    def clean_data(self, df: pd.DataFrame, 
                   target_column: str = 'load',
                   time_column: str = 'datetime') -> pd.DataFrame:
        """
        清洗数据：处理缺失值、异常值等
        
        Args:
            df: 原始数据DataFrame
            target_column: 目标列名（负荷列）
            time_column: 时间列名
            
        Returns:
            清洗后的数据DataFrame
        """
        logger.info(f"开始清洗数据，原始数据形状: {df.shape}")
        
        # 1. 处理缺失值
        df = self.handle_missing_values(df, target_column, time_column)
        
        # 2. 检测和处理异常值
        df = self.handle_outliers(df, target_column)
        
        # 3. 数据类型转换
        df = self.convert_dtypes(df)
        
        logger.info(f"数据清洗完成，清洗后数据形状: {df.shape}")
        return df
    
    def handle_missing_values(self, 
                             df: pd.DataFrame,
                             target_column: str,
                             time_column: str) -> pd.DataFrame:
        """
        处理缺失值
        
        Args:
            df: 数据DataFrame
            target_column: 目标列名
            time_column: 时间列名
            
        Returns:
            处理后的DataFrame
        """
        logger.info("处理缺失值")
        
        # 检查缺失率
        missing_rate = df[target_column].isna().sum() / len(df)
        logger.info(f"缺失率: {missing_rate:.2%}")
        
        if missing_rate > self.missing_threshold:
            logger.warning(f"缺失率超过阈值 {self.missing_threshold}，考虑删除该列")
        
        # 时序数据使用线性插值
        if time_column in df.columns:
            # 确保时间列是datetime类型
            if not pd.api.types.is_datetime64_any_dtype(df[time_column]):
                df[time_column] = pd.to_datetime(df[time_column])
            
            # 按日期分组进行插值
            df = df.sort_values(time_column)
            df[target_column] = df.groupby(df[time_column].dt.date)[target_column].transform(
                lambda x: x.interpolate(method='linear', limit_direction='both')
            )
        else:
            df = df.sort_index()
            df[target_column] = df[target_column].interpolate(method='linear', limit_direction='both')
        
        # 剩余缺失值用前向填充和后向填充
        df[target_column] = df[target_column].ffill().bfill()
        
        return df
    
    def handle_outliers(self, 
                       df: pd.DataFrame,
                       target_column: str) -> pd.DataFrame:
        """
        检测和处理异常值
        
        Args:
            df: 数据DataFrame
            target_column: 目标列名
            
        Returns:
            处理后的DataFrame
        """
        logger.info(f"检测和处理异常值，方法: {self.outlier_method}")
        
        if self.outlier_method == '3sigma':
            # 3σ原则
            mean = df[target_column].mean()
            std = df[target_column].std()
            lower_bound = mean - 3 * std
            upper_bound = mean + 3 * std
            
            outliers = (df[target_column] < lower_bound) | (df[target_column] > upper_bound)
            outlier_count = outliers.sum()
            logger.info(f"检测到 {outlier_count} 个异常值")
            
            # 将异常值替换为边界值
            df.loc[df[target_column] < lower_bound, target_column] = lower_bound
            df.loc[df[target_column] > upper_bound, target_column] = upper_bound
            
        elif self.outlier_method == 'isolation_forest':
            # 使用孤立森林（需要实现）
            logger.warning("孤立森林方法待实现，使用3σ方法")
            return self.handle_outliers(df, target_column)
        
        return df
    
    def convert_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        转换数据类型
        
        Args:
            df: 数据DataFrame
            
        Returns:
            转换后的DataFrame
        """
        logger.info("转换数据类型")
        
        # 确保时间列为datetime类型
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
        
        # date列保持为date类型（不是datetime）
        if 'date' in df.columns:
            if not isinstance(df['date'].dtype, pd.core.dtypes.dtypes.DatetimeTZDtype):
                # 如果已经是date类型，不需要转换
                if not isinstance(df['date'].iloc[0] if len(df) > 0 else None, type(pd.Timestamp.now().date())):
                    try:
                        df['date'] = pd.to_datetime(df['date']).dt.date
                    except:
                        pass
        
        return df
    
    def aggregate_by_level(self,
                          df: pd.DataFrame,
                          level: str = 'market') -> pd.DataFrame:
        """
        按不同层级聚合数据
        
        Args:
            df: 企业级负荷数据
            level: 聚合层级
                - 'market': 全市场
                - 'company': 企业级（不聚合）
                - 'company_type': 按企业类型聚合
                
        Returns:
            聚合后的DataFrame
        """
        logger.info(f"按层级聚合数据: {level}")
        
        if level == 'market':
            # 全市场聚合
            agg_df = df.groupby(['date', 'time_point'])['load'].sum().reset_index()
            agg_df['company'] = '全市场'
            return agg_df
        
        elif level == 'company':
            # 企业级，不聚合
            return df
        
        elif level == 'company_type':
            # 按企业类型聚合
            if 'company_type' not in df.columns:
                logger.warning("企业类型列不存在，无法按类型聚合")
                return df
            agg_df = df.groupby(['date', 'time_point', 'company_type'])['load'].sum().reset_index()
            return agg_df
        
        else:
            raise ValueError(f"未知的聚合层级: {level}")
    
    def create_wide_table(self,
                         df: pd.DataFrame,
                         id_columns: List[str],
                         value_column: str = 'load',
                         time_column: str = 'time_point') -> pd.DataFrame:
        """
        创建宽表（将时间点从行转换为列）
        
        Args:
            df: 长格式数据
            id_columns: 标识列（如日期、企业等）
            value_column: 数值列
            time_column: 时间点列（0-95）
            
        Returns:
            宽表DataFrame，列包括id_columns + time_00, time_01, ..., time_95
        """
        logger.info("创建宽表")
        
        # 确保时间点列存在且为数值类型
        if time_column not in df.columns:
            raise ValueError(f"时间点列 {time_column} 不存在")
        
        # 获取其他列（非id列、非时间列、非目标列）
        other_columns = [col for col in df.columns 
                        if col not in id_columns + [time_column, value_column]]
        
        # 创建宽表
        pivot_df = df.pivot_table(
            index=id_columns + other_columns,
            columns=time_column,
            values=value_column,
            aggfunc='first'
        ).reset_index()
        
        # 重命名列
        new_columns = id_columns + other_columns
        time_columns = [f'{value_column}_t{i:02d}' for i in range(96)]
        
        # 处理pivot后的列名
        # pivot后的列名可能是MultiIndex，需要处理
        if isinstance(pivot_df.columns, pd.MultiIndex):
            pivot_df.columns = [col[0] if col[0] in new_columns else 
                               f'{value_column}_t{int(col[1]):02d}' if isinstance(col[1], (int, float)) else 
                               str(col[1]) 
                               for col in pivot_df.columns]
        else:
            pivot_df.columns = new_columns + [f'{value_column}_t{int(col):02d}' 
                                              if str(col).isdigit() else col 
                                              for col in pivot_df.columns[len(new_columns):]]
        
        logger.info(f"宽表创建完成，形状: {pivot_df.shape}")
        return pivot_df
