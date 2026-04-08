# 数据处理脚本

## 脚本说明

### 01_process_load_data.py

负荷数据处理主脚本，负责：
1. 加载全市场负荷数据
2. 加载各企业负荷数据
3. 加载外部数据（气温、企业信息等）
4. 数据清洗（缺失值处理、异常值检测）
5. 按不同层级聚合数据
6. 创建宽表

## 使用方法

```bash
# 激活环境
conda activate power_predict

# 运行脚本
python scripts/data_processing/01_process_load_data.py
```

## 输出文件

- `processed/load_data/market_load_cleaned.parquet` - 清洗后的全市场负荷数据
- `processed/load_data/company_load_cleaned.parquet` - 清洗后的企业负荷数据
- `processed/load_data/wide_table/market_wide.parquet` - 全市场宽表
- `processed/load_data/wide_table/company_wide.parquet` - 企业宽表
