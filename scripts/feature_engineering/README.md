# 特征工程脚本

## 脚本说明

### 01_build_load_features.py

负荷特征工程主脚本，负责：
1. 加载处理后的数据
2. 特征分析（基本统计、时间模式、企业模式）
3. 构建各类特征：
   - 时间特征（星期、节假日、季节、峰谷平等）
   - 滞后特征（D-1至D-7）
   - 滚动特征（7天/30天窗口）
   - 气温特征（如可用）
   - 企业类型特征
4. 生成用于预测的宽表：
   - 全市场预测宽表
   - 企业统一预测宽表（方式1：全部统一一个模型）
   - 企业分类预测宽表（方式2和3：按企业类型分类）

## 使用方法

```bash
# 激活环境
conda activate power_predict

# 运行脚本
python scripts/feature_engineering/01_build_load_features.py
```

## 输出文件

### 特征数据
- `processed/features_engineered/load/market_features.parquet` - 全市场特征数据
- `processed/features_engineered/load/company_features.parquet` - 企业特征数据

### 预测宽表
- `processed/features_engineered/load/prediction_tables/market_prediction_table.parquet` - 全市场预测宽表
- `processed/features_engineered/load/prediction_tables/company_unified_prediction_table.parquet` - 企业统一预测宽表（方式1）
- `processed/features_engineered/load/prediction_tables/company_category_*_prediction_table.parquet` - 企业分类预测宽表（方式2和3）

### 分析结果
- `outputs/metrics/load/market_statistics.csv` - 全市场统计信息
- `outputs/metrics/load/market_hourly_patterns.csv` - 全市场小时模式
- `outputs/metrics/load/company_statistics.csv` - 企业统计信息
