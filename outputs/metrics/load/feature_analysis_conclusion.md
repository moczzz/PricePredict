# 负荷预测 · 特征分析结论（PPT 可直接复制）

---

## 特征构成

- 总特征：**26 维**（统一模型 +1 维 `is_market`）
- 时间特征 **14 个**：time_point, year, month, day, weekday, is_weekend, day_of_year, week_of_year, is_holiday, season, hour, minute, peak_valley_flat, is_workday
- 滞后特征 **2 个**：lag_1d, lag_7d
- 滚动特征 **10 个**：7 天/30 天窗口 mean, std, max, min, median
- 市场侧可增：气温相关特征

---

## 相关性结论

- **全市场**：负荷 3.1 万～15.9 万 MW，日/周/月周期明显；滞后、滚动与负荷相关性高
- **企业**：445 家、超 1200 万条；企业间差异大（平均负荷 0～8.5）；时间、滞后、滚动均有预测潜力
- 建议：按相关性选 Top 特征 + 模型重要性二次筛选

---

## 模型特征重要性（LightGBM）

- **滞后**：lag_1d、lag_7d 居前两位，最强预测因子
- **滚动**：rolling_mean_7d/30d、7d 的 min/max/median 贡献大；7d 优于 30d
- **时间**：time_point、day_of_year、peak_valley_flat、weekday、hour、is_workday 重要；minute、season 较弱
- **统一模型**：is_market 重要性低；滞后与滚动主导

---

## 市场 vs 企业对比

| 维度     | 全市场              | 企业                    |
|----------|---------------------|-------------------------|
| 负荷量级 | 3.1 万～15.9 万 MW  | -6～27 MW，企业间差异大 |
| 数据量   | 约 10.5 万条        | 超 1200 万条（445 家）  |
| 特征有效 | 滞后、滚动、时间    | 同上                    |
| 重要性   | lag_1d > lag_7d > 滚动均值 > time_point | 与市场一致 |

---

## 结论与建议

- **特征体系有效**：26 维时间+滞后+滚动已验证，可作为负荷预测基线
- **优先保留**：lag_1d、lag_7d；7 天滚动（mean/min/max）；时间中的 time_point、day_of_year、peak_valley_flat、weekday
- **后续**：市场/企业分别特征选择；气温等外部特征；训练后做特征重要性复盘
