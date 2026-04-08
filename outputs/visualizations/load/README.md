# 负荷特征工程可视化

本目录存放特征工程相关的图表，由 `scripts/visualization/plot_load_feature_summary.py` 生成。

## 图表说明

| 文件名 | 说明 |
|--------|------|
| `load_feature_type_pie.png` | **特征类型数量饼图**：时间特征、滞后特征、滚动特征的数量占比 |
| `load_feature_target_correlation.png` | **关键特征与目标相关性图**：各特征与负荷目标（load）的 Pearson 相关系数，按绝对值取前 20 个 |

## 生成方式

在项目根目录执行：

```bash
python scripts/visualization/plot_load_feature_summary.py
```

- 饼图使用配置中的特征类型定义生成，无需数据文件。
- 相关性图会依次尝试加载：`processed/features_engineered/load/market_features.parquet` → `processed/load_data/market_load_cleaned.parquet`（并在内存中构建特征）→ 若均不存在则使用合成数据生成示例图。
