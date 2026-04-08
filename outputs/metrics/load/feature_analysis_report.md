# 负荷特征分析报告

## 一、全市场特征分析

### 1.1 基本统计信息

- **数据量**: 105,216 条记录
- **平均负荷**: 98,349.71
- **标准差**: 22,512.53
- **最小值**: 30,807.53
- **最大值**: 159,193.00
- **中位数**: 98,527.00
- **25%分位数**: 83,769.00
- **75%分位数**: 113,765.00

### 1.2 时间模式分析

#### 小时模式
- 已保存到: `market_analysis/hourly_patterns.csv`
- 包含24小时的平均负荷、标准差、最小值、最大值

#### 星期模式
- 已保存到: `market_analysis/weekday_patterns.csv`
- 包含周一至周日的平均负荷和标准差

#### 月份模式
- 已保存到: `market_analysis/monthly_patterns.csv`
- 包含1-12月的平均负荷和标准差

### 1.3 特征相关性分析

- **相关性矩阵**: 已保存到 `market_analysis/correlation_matrix.csv`
- 分析了Top 30特征与负荷的相关性
- 生成了相关性热力图: `market_analysis/visualizations/correlation_heatmap.png`

### 1.4 可视化图表

1. **负荷分布图**: `market_analysis/visualizations/load_distribution.png`
   - 直方图
   - 箱线图
   - 时间序列图
   - Q-Q图

2. **时间模式图**: `market_analysis/visualizations/temporal_patterns.png`
   - 小时模式
   - 星期模式
   - 月份模式
   - Top 20特征相关性

3. **相关性热力图**: `market_analysis/visualizations/correlation_heatmap.png`

---

## 二、企业特征分析

### 2.1 基本统计信息（采样数据）

- **企业数量**: 445 个
- **采样数据量**: 1,000,000 条记录（原始数据: 12,542,608 条）
- **平均负荷**: 0.22
- **标准差**: 0.73
- **最小值**: -5.99
- **最大值**: 26.89
- **中位数**: 0.06

### 2.2 企业模式分析

- **企业统计信息**: 已保存到 `company_analysis/company_statistics.csv`
- **企业平均负荷范围**: 0.00 - 8.50
- 包含每个企业的：
  - 记录数
  - 平均负荷
  - 标准差
  - 最小值
  - 最大值
  - 中位数

### 2.3 时间模式分析

- **小时模式**: `company_analysis/hourly_patterns.csv`
- **星期模式**: `company_analysis/weekday_patterns.csv`
- **月份模式**: `company_analysis/monthly_patterns.csv`

### 2.4 特征相关性分析

- **相关性矩阵**: 已保存到 `company_analysis/correlation_matrix.csv`
- 分析了Top 30特征与负荷的相关性

### 2.5 可视化图表

1. **负荷分布图**: `company_analysis/visualizations/load_distribution.png`
   - 直方图
   - 箱线图
   - 时间序列图
   - Q-Q图

2. **企业模式图**: `company_analysis/visualizations/company_patterns.png`
   - 企业平均负荷分布
   - 企业负荷标准差分布
   - Top 20 企业（按平均负荷）
   - Top 20 特征相关性

---

## 三、分析结果文件清单

### 全市场分析文件
```
outputs/metrics/load/market_analysis/
├── basic_statistics.csv          # 基本统计信息
├── hourly_patterns.csv           # 小时模式
├── weekday_patterns.csv          # 星期模式
├── monthly_patterns.csv          # 月份模式
├── correlation_matrix.csv        # 特征相关性矩阵
└── visualizations/
    ├── load_distribution.png     # 负荷分布图
    ├── correlation_heatmap.png  # 相关性热力图
    └── temporal_patterns.png     # 时间模式图
```

### 企业分析文件
```
outputs/metrics/load/company_analysis/
├── basic_statistics.csv          # 基本统计信息（采样）
├── company_statistics.csv        # 企业统计信息
├── hourly_patterns.csv           # 小时模式
├── weekday_patterns.csv          # 星期模式
├── monthly_patterns.csv          # 月份模式
├── correlation_matrix.csv        # 特征相关性矩阵
└── visualizations/
    ├── load_distribution.png     # 负荷分布图
    └── company_patterns.png     # 企业模式图
```

### 摘要文件
```
outputs/metrics/load/
└── analysis_summary.txt          # 分析摘要
```

---

## 四、主要发现

### 4.1 全市场特征

1. **负荷范围**: 30,807 - 159,193，平均约98,350
2. **时间模式**: 存在明显的日、周、月周期性
3. **特征相关性**: 滞后特征和滚动特征与负荷相关性较高

### 4.2 企业特征

1. **企业数量**: 445个企业
2. **负荷分布**: 企业间差异较大，平均负荷范围0.00-8.50
3. **数据规模**: 总数据量超过1200万条记录
4. **特征有效性**: 时间特征、滞后特征、滚动特征都显示出良好的预测潜力

---

## 五、下一步建议

1. **特征选择**: 根据相关性分析结果，选择Top特征进行模型训练
2. **模型训练**: 使用分析好的特征进行模型训练
3. **特征重要性**: 在模型训练后，进一步分析特征重要性
4. **特征工程优化**: 根据分析结果，优化特征工程策略

---

**分析完成时间**: 2026-01-28
**分析脚本**: `scripts/feature_engineering/04_analyze_features.py`
