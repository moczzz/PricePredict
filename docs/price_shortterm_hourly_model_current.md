# 短期小时级日前电价模型（当前保留版本）

## 模型目标与约束

- **目标**：在给定参考日 \(D\) 的前提下，预测 **D+1 ~ D+4 共 96 小时**的日前电价（逐小时）。
- **数据时效约束**：预测时最多使用 **不晚于 D-5 12:00** 的历史数据（严格截断，避免泄露）。

## 当前“最佳保留”方案（combined）

当前线上保留并继续优化的方案为 **三段式组合**（不做长链递归，严格 cutoff-relative）：

- **Stage 1（主模型）**：`XGBoost` 回归模型，训练目标为 `log1p(price)`，预测后用 `expm1` 还原到原尺度。
- **Stage 2（纠偏 3/4 天）**：`Ridge` 残差纠偏器，仅对 **D+3/D+4** 生效（更稳健，避免把 D+1/D+2 拉偏）。
- **Bias 校准（纠偏 1/2 天）**：对 **D+1/D+2** 使用“偏置表”做保守校准（由验证集选择 key + 平滑系数）。

### 模型产物位置

目录：`models/price_models/xgb_shortterm_hourly_cutoff_relative_stacked/current/`

- **Stage 1 模型**：`stage1_model.json`
- **Stage 2 Ridge**：`stage2_ridge.joblib`
- **Bias 表**：`bias_table_dplus1_dplus2.csv`
- **元信息（特征、切分、选择的 bias key 等）**：`meta.json`

> 注：目录里也存在 `stage2_model.json`（历史实验产物），当前 combined 预测逻辑以 `stage2_ridge.joblib` 为准。

## 训练/验证/测试划分

以 `reference_date`（参考日 D）为单位做时间顺序切分（6:2:2）：

- refs_total = **1056**
- refs_train = **633**
- refs_val = **211**
- refs_test = **212**

（见 `meta.json` 的 `split` 字段）

## 输入数据要求（用于预测）

你需要提供一份小时级历史数据表（CSV/Parquet），至少包含：

- **时间列**：`datetime`（会按小时对齐）
- **目标列**：日前电价值（默认脚本会从候选列里自动匹配；建议列名为 `日前电价`）

模型预测 **单个 reference_date=D** 时，会自动：

- 计算 cutoff：`D-5 12:00`
- 仅使用 `<= cutoff` 的真实历史数据构造“cutoff-relative”特征
- 生成未来 96 小时的日历/预测步长（horizon）特征
- 输出 `D+1 00:00` 到 `D+4 23:00` 的预测

## 特征清单（用于 Stage 1）

Stage 1 使用的特征列（来自 `meta.json/base_feature_cols`）：

- **时间/日历特征**：`year, month, day, weekday, hour, day_of_year, week_of_year, season`
- **节假日/周末**：`is_holiday, is_weekend, is_workday`
- **预测步长（多步直接预测）**：
  - `horizon_h`（1..96）
  - `horizon_day`（1..4）
  - `horizon_hour`（0..23）
  - `horizon_hour_sin, horizon_hour_cos`
  - `horizon_day_sin, horizon_day_cos`
- **cutoff-relative 价格抽样（从 cutoff 往回取点）**：
  - `lag_from_cutoff_0h`
  - `lag_from_cutoff_24h, 48h, 72h`
  - `lag_from_cutoff_168h, 336h, 672h`
- **cutoff-relative 滚动统计（截至 cutoff，全部基于真实历史）**：
  - 均值/方差：`roll_mean_1d_to_cutoff, roll_std_1d_to_cutoff, roll_mean_3d_to_cutoff, roll_mean_7d_to_cutoff, roll_std_7d_to_cutoff, roll_mean_30d_to_cutoff`
  - 分位数/振幅（24/72/168 小时窗）：`p10_*, p50_*, p90_*, amp_*`
  - 差分：`delta_24h_at_cutoff, delta_48h_at_cutoff, delta_168h_at_cutoff`

### Stage 2 额外特征（用于 Ridge 纠偏）

Stage 2 在 Stage 1 特征基础上，额外加入（来自 `meta.json/stage2_extra_feature_cols`）：

- `stage1_pred`
- `stage1_pred_lag1`
- `stage1_pred_lag24`
- `stage1_pred_rollmean24`
- `stage1_pred_rollstd24`

这些是由 **同一条 96h 预测序列内部**派生出来的统计（不引入任何未来真实值，仍然无泄露）。

## 最新指标（测试集）

指标文件：`outputs/metrics/price/xgb_shortterm_hourly_cutoff_relative_stacked_6_2_2_metrics_20260325_215026.csv`

当前 combined（`stacked_stage2_bias12`）在 **测试集**上的表现：

- **overall**：MAE=56.576  RMSE=78.695  **MAPE=21.510%**
- **D+1**：MAPE=21.871%
- **D+2**：MAPE=22.039%
- **D+3**：MAPE=20.859%
- **D+4**：MAPE=21.268%

## 如何复现：生成预测 CSV 与对比图

### 1）生成单日 96h 预测（并自动合并真实值）

脚本：`scripts/predict_price_xgb_cutoff_relative_combined.py`

示例：

```bash
python scripts/predict_price_xgb_cutoff_relative_combined.py --reference_date 2025-11-15
```

输出默认写入：`outputs/predictions/price/price_xgb_combined_pred_*.csv`

### 2）从 CSV 绘制 pred vs true 图

脚本：`scripts/visualization/plot_price_pred_vs_true_from_csv.py`

示例：

```bash
python scripts/visualization/plot_price_pred_vs_true_from_csv.py --csv outputs/predictions/price/price_xgb_combined_pred_20251115_*.csv
```

输出默认写入：`outputs/visualizations/price/*.png`

