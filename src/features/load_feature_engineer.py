"""
负荷特征工程器
负责构建各类特征：时间特征、滞后特征、滚动特征、业务特征等
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from loguru import logger
from datetime import datetime, timedelta
import holidays


class LoadFeatureEngineer:
    """负荷特征工程器"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化特征工程器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.lag_days = self.config.get('lag_days', [5, 6, 7])  # 滞后天数，D-5 约束下最小 lag=5
        self.rolling_windows = self.config.get('rolling_windows', [7, 30])  # 滚动窗口
        self.data_latency_days = int(self.config.get('data_latency_days', 5))  # 数据滞后天数（当天只拿到 D-n）
        self.china_holidays = holidays.China(years=range(2023, 2026))
        
    def build_time_features(self,
                           df: pd.DataFrame,
                           time_column: str = 'datetime') -> pd.DataFrame:
        """
        构建时间特征
        
        Args:
            df: 数据DataFrame
            time_column: 时间列名
            
        Returns:
            添加了时间特征的DataFrame
        """
        logger.info("构建时间特征")
        
        df = df.copy()
        if time_column not in df.columns:
            raise ValueError(f"时间列 {time_column} 不存在")
        
        df[time_column] = pd.to_datetime(df[time_column])
        
        # 基本时间特征
        df['year'] = df[time_column].dt.year
        df['month'] = df[time_column].dt.month
        df['day'] = df[time_column].dt.day
        df['weekday'] = df[time_column].dt.dayofweek  # 0=Monday, 6=Sunday
        df['is_weekend'] = (df['weekday'] >= 5).astype(int)
        df['day_of_year'] = df[time_column].dt.dayofyear
        df['week_of_year'] = df[time_column].dt.isocalendar().week
        
        # 节假日特征
        df['is_holiday'] = df[time_column].dt.date.isin(self.china_holidays).astype(int)
        
        # 季节特征
        df['season'] = df[time_column].dt.month % 12 // 3 + 1  # 1=春, 2=夏, 3=秋, 4=冬
        
        # 时段特征（如果有时段列）
        if 'time_point' in df.columns:
            df['hour'] = df['time_point'] // 4  # 每4个时段为1小时
            df['minute'] = (df['time_point'] % 4) * 15  # 15分钟间隔
            
            # 峰谷平时段（根据广东电力市场规则）
            df['peak_valley_flat'] = self._classify_peak_valley_flat(df['time_point'])
        
        # 日期类型特征
        df['is_workday'] = (~df['is_weekend'] & ~df['is_holiday']).astype(int)
        
        new_features = [c for c in df.columns if c not in ['datetime', 'date', 'time_point', 'load']]
        logger.info(f"时间特征构建完成，新增 {len(new_features)} 个特征")
        return df
    
    def _classify_peak_valley_flat(self, time_points: pd.Series) -> pd.Series:
        """
        分类峰谷平时段
        
        Args:
            time_points: 时段序列（0-95）
            
        Returns:
            峰谷平分类序列（0=谷, 1=平, 2=峰）
        """
        # 广东电力市场峰谷平时段规则（示例，需根据实际规则调整）
        # 峰时段：8:00-11:00, 14:00-17:00, 19:00-22:00
        # 平时段：其他时段
        # 谷时段：23:00-7:00
        
        result = pd.Series(index=time_points.index, dtype=int)
        
        # 谷时段：23:00-7:00 (时段 92-95, 0-27)
        result[(time_points >= 92) | (time_points <= 27)] = 0
        
        # 峰时段：8:00-11:00 (32-43), 14:00-17:00 (56-67), 19:00-22:00 (76-87)
        result[((time_points >= 32) & (time_points <= 43)) |
               ((time_points >= 56) & (time_points <= 67)) |
               ((time_points >= 76) & (time_points <= 87))] = 2
        
        # 平时段：其他
        result[result.isna()] = 1
        
        return result
    
    def build_lag_features(self,
                          df: pd.DataFrame,
                          target_column: str = 'load',
                          group_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        构建滞后特征（符合 D-n 数据滞后约束）
        
        预测 T 日时只能使用 T-n 及更早的数据，故 lag 天数必须 >= data_latency_days。
        
        Args:
            df: 数据DataFrame
            target_column: 目标列名
            group_columns: 分组列（如企业、企业类型等）
            
        Returns:
            添加了滞后特征的DataFrame
        """
        lag_days = [d for d in self.lag_days if d >= self.data_latency_days]
        if not lag_days:
            lag_days = [self.data_latency_days, self.data_latency_days + 1, self.data_latency_days + 2]
            logger.warning(
                f"lag_days 均 < data_latency_days={self.data_latency_days}，"
                f"已自动调整为 {lag_days}"
            )
        logger.info(f"构建滞后特征（D-{self.data_latency_days} 约束），滞后天数: {lag_days}")

        df = df.copy()

        # 确保按时间排序
        if 'datetime' in df.columns:
            df = df.sort_values(['datetime'] + (group_columns or []))

        # 按分组构建滞后特征
        if group_columns:
            for lag_day in lag_days:
                df[f'lag_{lag_day}d'] = df.groupby(group_columns)[target_column].shift(lag_day * 96)
        else:
            for lag_day in lag_days:
                df[f'lag_{lag_day}d'] = df[target_column].shift(lag_day * 96)

        logger.info(f"滞后特征构建完成，新增 {len(lag_days)} 个特征")
        return df
    
    def build_rolling_features(self,
                              df: pd.DataFrame,
                              target_column: str = 'load',
                              group_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        构建滚动统计特征（符合 D-n 数据滞后约束）

        预测 T 日时只能使用 T-n 及更早的数据。滚动窗口应结束于 T-n，即
        rolling 在 T-n 处的值。对结果做 shift(-n*96) 使 T 行取到 T-n 处的 rolling 值。

        Args:
            df: 数据DataFrame
            target_column: 目标列名
            group_columns: 分组列

        Returns:
            添加了滚动特征的DataFrame
        """
        latency_periods = self.data_latency_days * 96  # 滞后对应的时段数
        logger.info(
            f"构建滚动特征（D-{self.data_latency_days} 约束），"
            f"窗口: {self.rolling_windows}，滞后 {latency_periods} 时段"
        )

        df = df.copy()

        # 确保按时间排序
        if 'datetime' in df.columns:
            df = df.sort_values(['datetime'] + (group_columns or []))

        for window in self.rolling_windows:
            window_size = window * 96  # 转换为时段数

            if group_columns:
                grouped = df.groupby(group_columns)[target_column]
            else:
                grouped = df[target_column]

            def _rolling_shifted(series: pd.Series, agg: str) -> pd.Series:
                """先 rolling 再 shift，使 T 行得到 T-n 处的 rolling 值"""
                r = series.rolling(window=window_size, min_periods=1)
                if agg == 'mean':
                    out = r.mean()
                elif agg == 'std':
                    out = r.std()
                elif agg == 'max':
                    out = r.max()
                elif agg == 'min':
                    out = r.min()
                elif agg == 'median':
                    out = r.median()
                else:
                    raise ValueError(f"Unknown agg: {agg}")
                return out.shift(-latency_periods)  # shift 使 T 行取到 T-n 处的值

            df[f'rolling_mean_{window}d'] = grouped.transform(
                lambda x: _rolling_shifted(x, 'mean')
            )
            df[f'rolling_std_{window}d'] = grouped.transform(
                lambda x: _rolling_shifted(x, 'std')
            )
            df[f'rolling_max_{window}d'] = grouped.transform(
                lambda x: _rolling_shifted(x, 'max')
            )
            df[f'rolling_min_{window}d'] = grouped.transform(
                lambda x: _rolling_shifted(x, 'min')
            )
            df[f'rolling_median_{window}d'] = grouped.transform(
                lambda x: _rolling_shifted(x, 'median')
            )

        logger.info(f"滚动特征构建完成，新增 {len(self.rolling_windows) * 5} 个特征")
        return df
    
    def _remove_company_prefix(self, company_name: str) -> str:
        """
        去除企业名称的前缀（如A028、AC16等）
        
        Args:
            company_name: 企业名称
            
        Returns:
            去除前缀后的企业名称
        """
        if pd.isna(company_name):
            return ''
        
        name_str = str(company_name).strip()
        
        # 匹配常见的前缀模式：
        # 1. 纯数字前缀（如"11093广东...")
        # 2. 字母+数字（如"A028..."、"AC16..."）
        # 3. 字母+数字+连字符（如"A175-1..."）
        # 4. 字母+数字+字母（如"AYH010780..."）
        
        import re
        # 方法1: 匹配开头的字母数字组合，直到遇到中文字符
        # 例如: "A028广州港集团有限公司" -> "广州港集团有限公司"
        pattern1 = r'^[A-Za-z0-9\-]+(?=[\u4e00-\u9fa5])'
        name_cleaned = re.sub(pattern1, '', name_str)
        
        # 方法2: 如果方法1没效果，尝试查找第一个中文字符的位置
        if name_cleaned == name_str:
            match = re.search(r'[\u4e00-\u9fa5]', name_str)
            if match:
                start_idx = match.start()
                # 检查前面是否是前缀（字母数字组合）
                prefix = name_str[:start_idx]
                if re.match(r'^[A-Za-z0-9\-]+$', prefix):
                    name_cleaned = name_str[start_idx:]
        
        # 方法3: 如果还是没找到，尝试查找"公司"、"有限公司"等关键词
        if name_cleaned == name_str:
            for keyword in ['公司', '有限公司', '股份公司', '（', '(']:
                idx = name_str.find(keyword)
                if idx > 0:
                    prefix = name_str[:idx]
                    # 检查前面是否是前缀（字母数字组合）
                    if re.match(r'^[A-Za-z0-9\-]+$', prefix):
                        name_cleaned = name_str[idx:]
                        break
        
        # 如果还是没找到，返回原名称
        return name_cleaned if name_cleaned else name_str
    
    def _match_company_name(self, company_name: str, mapping_names: pd.Series) -> Optional[str]:
        """
        智能匹配企业名称（处理前缀问题）
        
        Args:
            company_name: 要匹配的企业名称
            mapping_names: 匹配文件中的企业名称Series
            
        Returns:
            匹配到的企业名称（原始格式），如果未匹配到返回None
        """
        if pd.isna(company_name):
            return None
        
        company_name = str(company_name).strip()
        
        # 1. 直接匹配
        if company_name in mapping_names.values:
            return company_name
        
        # 2. 去除前缀后匹配
        company_cleaned = self._remove_company_prefix(company_name)
        
        # 如果去除前缀后名称不同，说明有前缀，进行模糊匹配
        if company_cleaned != company_name:
            for mapping_name in mapping_names:
                if pd.isna(mapping_name):
                    continue
                
                mapping_str = str(mapping_name).strip()
                mapping_cleaned = self._remove_company_prefix(mapping_str)
                
                # 检查去除前缀后的名称是否匹配
                if company_cleaned == mapping_cleaned:
                    return mapping_str
                
                # 检查是否包含关系（去除前缀后）
                if company_cleaned in mapping_cleaned or mapping_cleaned in company_cleaned:
                    return mapping_str
        
        # 3. 如果特征数据中的名称没有前缀，尝试匹配匹配文件中去除前缀后的名称
        for mapping_name in mapping_names:
            if pd.isna(mapping_name):
                continue
            
            mapping_str = str(mapping_name).strip()
            mapping_cleaned = self._remove_company_prefix(mapping_str)
            
            # 如果匹配文件中的名称有前缀，且去除前缀后与特征数据中的名称匹配
            if mapping_cleaned != mapping_str and company_name == mapping_cleaned:
                return mapping_str
            
            # 检查包含关系
            if company_name in mapping_cleaned or mapping_cleaned in company_name:
                return mapping_str
        
        return None
    
    def build_temperature_features(self,
                                  df: pd.DataFrame,
                                  temperature_data: pd.DataFrame,
                                  company_mapping: pd.DataFrame) -> pd.DataFrame:
        """
        构建气温特征
        
        Args:
            df: 负荷数据DataFrame
            temperature_data: 气温数据DataFrame，包含[address, datetime, temp]
            company_mapping: 企业-气温区域匹配DataFrame，包含[企业名称, 匹配气温区域]
            
        Returns:
            添加了气温特征的DataFrame
        """
        logger.info("构建气温特征")
        
        if temperature_data.empty or company_mapping.empty:
            logger.warning("气温数据或企业匹配数据为空，跳过气温特征构建")
            return df
        
        df = df.copy()
        
        # 1. 准备企业-气温区域映射字典（支持多种列名）
        temp_region_col = None
        for col in ['匹配气温区域', '气温地区', '气温区域', '匹配气温地区']:
            if col in company_mapping.columns:
                temp_region_col = col
                break
        
        if '企业名称' not in company_mapping.columns or temp_region_col is None:
            logger.warning(f"企业匹配数据格式不正确，需要的列: 企业名称, {temp_region_col}")
            logger.info(f"实际列名: {list(company_mapping.columns)}")
            return df
        
        # 创建映射字典（原始企业名称 -> 气温区域）
        company_temp_mapping_raw = dict(zip(
            company_mapping['企业名称'],
            company_mapping[temp_region_col]
        ))
        
        # 2. 为每个企业匹配气温区域（处理前缀问题）
        if 'company' in df.columns:
            logger.info("开始匹配企业名称到气温区域...")
            unique_companies = df['company'].unique()
            matched_count = 0
            unmatched_companies = []
            
            # 创建匹配字典
            company_temp_mapping = {}
            for company in unique_companies:
                matched_name = self._match_company_name(company, company_mapping['企业名称'])
                if matched_name:
                    company_temp_mapping[company] = company_temp_mapping_raw[matched_name]
                    matched_count += 1
                else:
                    unmatched_companies.append(company)
            
            logger.info(f"企业匹配完成: {matched_count}/{len(unique_companies)} 个企业成功匹配")
            if unmatched_companies:
                logger.warning(f"未匹配的企业数量: {len(unmatched_companies)}")
                logger.debug(f"未匹配的企业示例（前10个）: {unmatched_companies[:10]}")
            
            df['temp_region'] = df['company'].map(company_temp_mapping)
        else:
            # 全市场数据，使用默认区域或第一个可用区域
            default_region = company_mapping[temp_region_col].iloc[0] if len(company_mapping) > 0 else None
            df['temp_region'] = default_region
        
        # 3. 准备气温数据：确保datetime列存在且为datetime类型
        temp_df = temperature_data.copy()
        if 'datetime' not in temp_df.columns:
            logger.warning("气温数据缺少datetime列，跳过气温特征构建")
            return df
        
        temp_df['datetime'] = pd.to_datetime(temp_df['datetime'])
        
        # 4. 合并气温数据
        # 将负荷数据的datetime四舍五入到小时（因为气温数据是小时级的）
        df['datetime_hour'] = pd.to_datetime(df['datetime']).dt.floor('H')
        
        # 合并气温数据
        df = df.merge(
            temp_df[['address', 'datetime', 'temp']],
            left_on=['temp_region', 'datetime_hour'],
            right_on=['address', 'datetime'],
            how='left'
        )
        
        # 5. 构建气温相关特征
        if 'temp' in df.columns:
            # 当前温度
            df['temperature'] = df['temp']
            
            # 按企业/区域分组计算滚动统计特征
            if 'company' in df.columns:
                grouped = df.groupby('company')['temp']
            else:
                grouped = df['temp']
            
            # 24小时滚动均值（1天）
            df['temp_rolling_mean_24h'] = grouped.transform(
                lambda x: x.rolling(window=24, min_periods=1).mean()
            )
            
            # 7天滚动均值
            df['temp_rolling_mean_7d'] = grouped.transform(
                lambda x: x.rolling(window=7*24, min_periods=1).mean()
            )
            
            # 温度变化率（当前温度 - 前1小时温度）
            df['temp_diff_1h'] = grouped.transform(lambda x: x.diff(1))
            
            # 温度变化率（当前温度 - 前24小时温度）
            df['temp_diff_24h'] = grouped.transform(lambda x: x.diff(24))
            
            # 删除临时列
            df = df.drop(columns=['datetime_hour', 'address', 'temp', 'temp_region'], errors='ignore')
            # merge 可能导致 datetime 变为 datetime_x，统一恢复为 datetime
            if 'datetime' not in df.columns and 'datetime_x' in df.columns:
                df['datetime'] = df['datetime_x']
                df = df.drop(columns=['datetime_x'], errors='ignore')
        else:
            logger.warning("合并后未找到温度数据，跳过气温特征构建")
            df = df.drop(columns=['datetime_hour', 'temp_region'], errors='ignore')
            if 'datetime' not in df.columns and 'datetime_x' in df.columns:
                df['datetime'] = df['datetime_x']
                df = df.drop(columns=['datetime_x'], errors='ignore')

        logger.info("气温特征构建完成")
        return df
    
    def build_company_type_features(self,
                                   df: pd.DataFrame,
                                   company_info: pd.DataFrame) -> pd.DataFrame:
        """
        构建企业类型特征
        
        Args:
            df: 数据DataFrame
            company_info: 企业信息DataFrame（包含企业类型）
            
        Returns:
            添加了企业类型特征的DataFrame
        """
        logger.info("构建企业类型特征")
        
        if company_info.empty:
            logger.warning("企业信息数据为空，跳过企业类型特征构建")
            return df
        
        df = df.copy()
        
        # 合并企业信息
        if 'company' in df.columns and '企业名称' in company_info.columns:
            # 选择要合并的列
            merge_cols = ['企业名称']
            if '企业地址' in company_info.columns:
                merge_cols.append('企业地址')
            
            df = df.merge(
                company_info[merge_cols],
                left_on='company',
                right_on='企业名称',
                how='left'
            )
            
            # 从企业名称和地址中提取企业类型
            if '企业地址' in df.columns:
                df['company_type'] = self._classify_company_type(df['company'], df['企业地址'])
            else:
                df['company_type'] = self._classify_company_type(df['company'], None)
            
            # 删除临时列
            df = df.drop(columns=['企业名称', '企业地址'], errors='ignore')
        else:
            logger.warning("数据中缺少company列或企业信息格式不正确，跳过企业类型特征构建")
        
        return df
    
    def _classify_company_type(self, company_names: pd.Series, addresses: Optional[pd.Series] = None) -> pd.Series:
        """
        根据企业名称和地址分类企业类型
        
        Args:
            company_names: 企业名称序列
            addresses: 地址序列（可选）
            
        Returns:
            企业类型序列
        """
        # 定义行业关键词映射
        industry_keywords = {
            '制造业': ['制造', '工业', '生产', '加工', '机械', '电子', '化工', '纺织', '食品', '钢铁', '金属', '塑料', '印刷', '包装'],
            '服务业': ['服务', '管理', '咨询', '科技', '软件', '信息', '通信', '网络', '数据', '技术'],
            '商业': ['贸易', '商贸', '商业', '销售', '零售', '批发', '市场'],
            '能源': ['能源', '电力', '新能源', '光伏', '风电', '充电', '电池'],
            '房地产': ['地产', '置业', '房产', '建设', '建筑', '开发'],
            '交通': ['交通', '运输', '物流', '港口', '机场', '高速'],
            '医疗': ['医疗', '医院', '药业', '制药', '健康'],
            '教育': ['教育', '学校', '培训', '学院'],
            '金融': ['金融', '银行', '投资', '证券', '保险'],
        }
        
        result = []
        for idx, name in company_names.items():
            if pd.isna(name):
                result.append('unknown')
                continue
            
            name_str = str(name).lower()
            classified = False
            
            # 根据企业名称关键词分类
            for industry, keywords in industry_keywords.items():
                for keyword in keywords:
                    if keyword in name_str:
                        result.append(industry)
                        classified = True
                        break
                if classified:
                    break
            
            # 如果未分类，检查地址
            if not classified and addresses is not None and idx < len(addresses):
                addr = addresses.iloc[idx] if not pd.isna(addresses.iloc[idx]) else ''
                addr_str = str(addr).lower()
                
                for industry, keywords in industry_keywords.items():
                    for keyword in keywords:
                        if keyword in addr_str:
                            result.append(industry)
                            classified = True
                            break
                    if classified:
                        break
            
            if not classified:
                result.append('other')
        
        return pd.Series(result, index=company_names.index)
    
    def build_all_features(self,
                          df: pd.DataFrame,
                          target_column: str = 'load',
                          group_columns: Optional[List[str]] = None,
                          temperature_data: Optional[pd.DataFrame] = None,
                          company_mapping: Optional[pd.DataFrame] = None,
                          company_info: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        构建所有特征
        
        Args:
            df: 数据DataFrame
            target_column: 目标列名
            group_columns: 分组列
            temperature_data: 气温数据
            company_mapping: 企业-气温区域匹配
            company_info: 企业信息
            
        Returns:
            添加了所有特征的DataFrame
        """
        logger.info("构建所有特征")
        
        # 1. 时间特征
        df = self.build_time_features(df)
        
        # 2. 滞后特征
        df = self.build_lag_features(df, target_column, group_columns)
        
        # 3. 滚动特征
        df = self.build_rolling_features(df, target_column, group_columns)
        
        # 4. 气温特征（如果提供）
        if temperature_data is not None and company_mapping is not None:
            df = self.build_temperature_features(df, temperature_data, company_mapping)
        
        # 5. 企业类型特征（如果提供）
        if company_info is not None:
            df = self.build_company_type_features(df, company_info)
        
        logger.info(f"所有特征构建完成，总特征数: {len(df.columns)}")
        return df
