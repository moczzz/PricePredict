"""
负荷数据加载器
负责从Excel文件加载原始负荷数据
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from loguru import logger


class LoadDataLoader:
    """负荷数据加载器"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化数据加载器
        
        Args:
            config: 配置字典，包含数据路径等信息
        """
        self.config = config or {}
        self.data_path = self.config.get('data_path', 'data/raw')
        self.external_data_path = self.config.get('external_data_path', 'data/external')
        
    def load_market_load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        加载全市场负荷数据
        
        Args:
            file_path: Excel文件路径，如果为None则使用配置中的路径
            
        Returns:
            全市场负荷数据DataFrame，包含列：[datetime, time_point, load]
        """
        if file_path is None:
            file_path = Path(self.data_path) / '2023-2025全市场负荷数据20260115.xlsx'
        
        logger.info(f"加载全市场负荷数据: {file_path}")
        
        if not Path(file_path).exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        xl_file = pd.ExcelFile(file_path)
        all_data = []
        
        # 处理实际负荷数据sheet（2023年实际负荷数据、2024年实际负荷数据、2025年实际负荷数据）
        actual_sheets = [s for s in xl_file.sheet_names if '实际负荷数据' in s]
        logger.info(f"找到实际负荷数据sheet: {actual_sheets}")
        
        for sheet_name in actual_sheets:
            logger.info(f"处理sheet: {sheet_name}")
            
            # 读取数据，跳过前5行（标题行）
            df = pd.read_excel(file_path, sheet_name=sheet_name, header=4)
            
            # 第一列是时间，最后一列是统调负荷（GZFZ0000135）
            time_col = df.columns[0]
            load_col = df.columns[-1]  # 统调负荷列
            
            # 提取时间和负荷数据
            df_subset = df[[time_col, load_col]].copy()
            df_subset.columns = ['datetime', 'load']
            
            # 转换时间格式
            df_subset['datetime'] = pd.to_datetime(df_subset['datetime'], errors='coerce')
            
            # 删除无效行
            df_subset = df_subset.dropna(subset=['datetime', 'load'])
            
            # 创建时间点列（0-95，每15分钟一个时段）
            df_subset['time_point'] = (
                df_subset['datetime'].dt.hour * 4 + 
                df_subset['datetime'].dt.minute // 15
            )
            
            # 创建日期列
            df_subset['date'] = df_subset['datetime'].dt.date
            
            all_data.append(df_subset)
        
        # 合并所有数据
        if all_data:
            result = pd.concat(all_data, ignore_index=True)
            result = result.sort_values(['datetime', 'time_point']).reset_index(drop=True)
            logger.info(f"加载完成，共 {len(result)} 条记录")
            return result[['datetime', 'date', 'time_point', 'load']]
        else:
            logger.warning("未找到实际负荷数据")
            return pd.DataFrame(columns=['datetime', 'date', 'time_point', 'load'])
    
    def load_company_load_data(self, 
                               data_dir: Optional[str] = None,
                               company_mapping_file: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        加载各企业负荷数据
        
        Args:
            data_dir: 企业负荷数据目录，包含多个Excel文件
            company_mapping_file: 企业匹配文件路径（企业名称地址清单.xlsx）
            
        Returns:
            字典，key为企业名称，value为该企业的负荷数据DataFrame
            格式: {企业名称: DataFrame([datetime, date, time_point, load, company])}
        """
        if data_dir is None:
            data_dir = Path(self.data_path) / '2025年历史电量及预测偏差'
        
        logger.info(f"加载企业负荷数据: {data_dir}")
        
        data_dir = Path(data_dir)
        if not data_dir.exists():
            raise FileNotFoundError(f"目录不存在: {data_dir}")
        
        # 查找所有Excel文件（排除临时文件）
        excel_files = []
        for pattern in ['**/SD06-2025年用户电量/*.xlsx', '**/SD718-2025年用户电量/*.xlsx']:
            files = list(data_dir.glob(pattern))
            # 排除临时文件（以~$开头的文件）
            files = [f for f in files if not f.name.startswith('~$')]
            excel_files.extend(files)
        
        logger.info(f"找到 {len(excel_files)} 个Excel文件")
        
        # 存储每个企业的数据
        company_data_dict = {}
        
        for file_path in excel_files:
            logger.info(f"处理文件: {file_path.name}")
            
            try:
                # 读取Excel文件
                xl_file = pd.ExcelFile(file_path)
                
                # 读取"模板"sheet
                if '模板' in xl_file.sheet_names:
                    df = pd.read_excel(file_path, sheet_name='模板')
                else:
                    df = pd.read_excel(file_path, sheet_name=0)
                
                # 检查必要的列
                # 直接使用列名匹配（处理可能的编码问题）
                seq_col = None
                code_col = None
                name_col = None
                date_col = None
                
                # 将列名转换为字符串进行匹配
                col_str_list = [str(col) for col in df.columns]
                
                # 查找列索引
                for idx, col_str in enumerate(col_str_list):
                    if '序号' in col_str or '序号' in col_str:
                        seq_col = df.columns[idx]
                    elif '代码' in col_str or '用户代码' in col_str:
                        code_col = df.columns[idx]
                    elif ('名称' in col_str and '用户' in col_str) or '购电用户名称' in col_str:
                        name_col = df.columns[idx]
                    elif '日期' in col_str:
                        date_col = df.columns[idx]
                
                if not all([seq_col, code_col, name_col, date_col]):
                    logger.warning(f"文件 {file_path.name} 缺少必要列")
                    logger.info(f"找到的列: {col_str_list[:10]}")  # 只显示前10个
                    logger.info(f"匹配结果: seq={seq_col}, code={code_col}, name={name_col}, date={date_col}")
                    # 尝试直接使用索引（如果列顺序固定）
                    if len(df.columns) >= 4:
                        try:
                            seq_col = df.columns[0]
                            code_col = df.columns[1]
                            name_col = df.columns[2]
                            date_col = df.columns[3]
                            logger.info(f"使用索引匹配: seq={seq_col}, code={code_col}, name={name_col}, date={date_col}")
                        except:
                            pass
                    
                    if not all([seq_col, code_col, name_col, date_col]):
                        continue
                
                # 获取时间列（00:00到23:00格式）
                time_cols = []
                for col in df.columns:
                    col_str = str(col)
                    # 匹配时间格式 HH:MM 或 HH:00
                    if ':' in col_str and any(char.isdigit() for char in col_str):
                        try:
                            # 尝试解析为时间
                            hour = int(col_str.split(':')[0])
                            if 0 <= hour <= 23:
                                time_cols.append(col)
                        except:
                            pass
                
                if not time_cols:
                    logger.warning(f"文件 {file_path.name} 没有找到时间列，跳过")
                    continue
                
                logger.info(f"找到 {len(time_cols)} 个时间列")
                
                # 将宽表转换为长表
                id_vars = [seq_col, code_col, name_col, date_col]
                df_long = pd.melt(
                    df,
                    id_vars=id_vars,
                    value_vars=time_cols,
                    var_name='hour',
                    value_name='load'
                )
                
                # 转换日期格式
                df_long[date_col] = pd.to_datetime(df_long[date_col].astype(str), format='%Y%m%d', errors='coerce')
                df_long = df_long.dropna(subset=[date_col])
                
                # 解析小时
                def parse_hour(hour_str):
                    try:
                        hour_str = str(hour_str)
                        if ':' in hour_str:
                            return int(hour_str.split(':')[0])
                        return int(hour_str)
                    except:
                        return None
                
                df_long['hour_num'] = df_long['hour'].apply(parse_hour)
                df_long = df_long.dropna(subset=['hour_num'])
                
                # 创建datetime列（日期 + 小时）
                df_long['datetime'] = pd.to_datetime(
                    df_long[date_col].dt.strftime('%Y-%m-%d') + ' ' + 
                    df_long['hour_num'].astype(int).astype(str).str.zfill(2) + ':00'
                )
                
                # 创建时间点列（0-95，每15分钟一个时段）
                # 由于数据是小时级的，我们需要展开为15分钟级
                expanded_rows = []
                for _, row in df_long.iterrows():
                    hour = int(row['hour_num'])
                    base_datetime = row['datetime']
                    load_value = row['load']
                    
                    if pd.isna(load_value) or load_value == 0:
                        continue
                    
                    # 每个小时展开为4个15分钟时段（00, 15, 30, 45）
                    for offset_minutes in [0, 15, 30, 45]:
                        time_point = hour * 4 + offset_minutes // 15
                        expanded_rows.append({
                            'datetime': base_datetime + pd.Timedelta(minutes=offset_minutes),
                            'date': base_datetime.date(),
                            'time_point': time_point,
                            'load': load_value / 4,  # 平均分配到4个时段
                            'company': row[name_col],
                            'company_code': row[code_col]
                        })
                
                # 合并到企业数据字典
                for company_name in df_long[name_col].unique():
                    if pd.isna(company_name):
                        continue
                    company_rows = [r for r in expanded_rows if r['company'] == company_name]
                    if company_rows:
                        company_df = pd.DataFrame(company_rows)
                        
                        if company_name in company_data_dict:
                            company_data_dict[company_name] = pd.concat(
                                [company_data_dict[company_name], company_df],
                                ignore_index=True
                            )
                        else:
                            company_data_dict[company_name] = company_df
                
            except Exception as e:
                logger.error(f"处理文件 {file_path.name} 时出错: {e}")
                continue
        
        # 对每个企业的数据进行排序和去重
        for company_name in company_data_dict:
            company_data_dict[company_name] = company_data_dict[company_name].sort_values(
                ['datetime', 'time_point']
            ).drop_duplicates(subset=['datetime', 'time_point']).reset_index(drop=True)
        
        logger.info(f"加载完成，共 {len(company_data_dict)} 个企业")
        return company_data_dict
    
    def load_temperature_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        加载气温数据
        
        Args:
            file_path: 气温数据CSV文件路径
            
        Returns:
            气温数据DataFrame，包含[address, datetime, temp]
        """
        if file_path is None:
            # 尝试多个可能的位置
            possible_paths = [
                Path(self.external_data_path) / 'hourly_temperature_2023_2025.csv',
                Path('data/external/hourly_temperature_2023_2025.csv'),
                Path('hourly_temperature_2023_2025.csv'),
            ]
            file_path = None
            for path in possible_paths:
                if path.exists():
                    file_path = path
                    break
        
        if file_path is None:
            logger.warning("气温数据文件不存在，尝试所有可能位置都未找到")
            return pd.DataFrame(columns=['address', 'datetime', 'temp'])
        
        logger.info(f"加载气温数据: {file_path}")
        df = pd.read_csv(file_path)
        df['datetime'] = pd.to_datetime(df['datetime'])
        return df
    
    def load_company_temperature_mapping(self, 
                                        file_path: Optional[str] = None) -> pd.DataFrame:
        """
        加载企业-气温区域匹配关系
        
        Args:
            file_path: 企业气温数据匹配清单文件路径
            
        Returns:
            企业-气温区域匹配DataFrame
        """
        if file_path is None:
            # 尝试多个可能的位置
            possible_paths = [
                Path(self.external_data_path) / '企业气温数据匹配清单.xlsx',
                Path('企业气温数据匹配清单.xlsx'),
                Path('data/external/企业气温数据匹配清单.xlsx'),
            ]
            file_path = None
            for path in possible_paths:
                if path.exists():
                    file_path = path
                    break
        
        if file_path is None:
            logger.warning("企业-气温区域匹配文件不存在，尝试所有可能位置都未找到")
            return pd.DataFrame()
        
        logger.info(f"加载企业-气温区域匹配: {file_path}")
        df = pd.read_excel(file_path)
        return df
    
    def load_company_info(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        加载企业信息（名称、地址、类型等）
        
        Args:
            file_path: 企业名称地址清单文件路径
            
        Returns:
            企业信息DataFrame
        """
        if file_path is None:
            # 尝试多个可能的位置
            possible_paths = [
                Path(self.external_data_path) / '企业名称地址清单.xlsx',
                Path('企业名称地址清单.xlsx'),
                Path('data/external/企业名称地址清单.xlsx'),
            ]
            file_path = None
            for path in possible_paths:
                if path.exists():
                    file_path = path
                    break
        
        if file_path is None:
            logger.warning("企业信息文件不存在，尝试所有可能位置都未找到")
            return pd.DataFrame()
        
        logger.info(f"加载企业信息: {file_path}")
        df = pd.read_excel(file_path)
        return df
    
    def merge_load_with_temperature(self,
                                    load_data: pd.DataFrame,
                                    temperature_data: pd.DataFrame,
                                    company_mapping: pd.DataFrame) -> pd.DataFrame:
        """
        合并负荷数据与气温数据
        
        Args:
            load_data: 负荷数据（包含企业标识，需有'company'列）
            temperature_data: 气温数据，包含[address, datetime, temp]
            company_mapping: 企业-气温区域匹配关系，包含[企业名称, 匹配气温区域]
            
        Returns:
            合并后的数据DataFrame，添加了temperature列
        """
        logger.info("合并负荷数据与气温数据")
        
        result = load_data.copy()
        
        # 确保load_data有company列
        if 'company' not in result.columns:
            logger.warning("负荷数据中没有'company'列，无法合并气温数据")
            return result
        
        # 标准化企业名称（移除代码前缀）
        def normalize_company_name(name):
            import re
            if pd.isna(name):
                return None
            name_str = str(name)
            # 移除代码前缀，如"11093：广东粤泰科技有限公司" -> "广东粤泰科技有限公司"
            name_str = re.sub(r'^[A-Z0-9-]+：', '', name_str).strip()
            return name_str
        
        # 创建企业名称到气温区域的映射
        company_temp_map = {}
        if '企业名称' in company_mapping.columns and '匹配气温区域' in company_mapping.columns:
            for _, row in company_mapping.iterrows():
                company_name = normalize_company_name(row['企业名称'])
                temp_region = row['匹配气温区域']
                if company_name:
                    company_temp_map[company_name] = temp_region
        
        # 为每个企业匹配气温区域
        result['temp_region'] = result['company'].apply(
            lambda x: company_temp_map.get(normalize_company_name(x), None)
        )
        
        # 准备气温数据：按区域和时间聚合
        temp_data_prep = temperature_data.copy()
        temp_data_prep['datetime'] = pd.to_datetime(temp_data_prep['datetime'])
        temp_data_prep['date'] = temp_data_prep['datetime'].dt.date
        temp_data_prep['hour'] = temp_data_prep['datetime'].dt.hour
        
        # 合并气温数据
        result['date'] = pd.to_datetime(result['datetime']).dt.date
        result['hour'] = pd.to_datetime(result['datetime']).dt.hour
        
        # 按区域、日期、小时合并
        merged = result.merge(
            temp_data_prep[['address', 'date', 'hour', 'temp']],
            left_on=['temp_region', 'date', 'hour'],
            right_on=['address', 'date', 'hour'],
            how='left'
        )
        
        # 重命名并清理
        merged = merged.rename(columns={'temp': 'temperature'})
        merged = merged.drop(columns=['address', 'temp_region'], errors='ignore')
        
        logger.info(f"合并完成，共 {len(merged)} 条记录，其中 {merged['temperature'].notna().sum()} 条有气温数据")
        
        return merged
