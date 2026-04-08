# 负荷预测方法对比总结（方法一 vs 方法二）

> 截止：2026-01-28，基于当前已完成的数据清洗、特征工程和模型训练结果的阶段性总结，对比"方法一（统一模型）"和"方法二（独立模型）"的效果。

---

## 1. 三种建模思路回顾

- **方法一（已实现）**：全市场负荷 + 全体企业负荷，共用一个统一的回归模型（统一特征、统一训练框架，按 `is_market` 区分来源）。
- **方法二（已实现）**：全市场一个模型 + 全企业共用一个模型（两个独立模型，分别针对"统调总负荷"和"企业总群体"）。
- **方法三（规划中）**：全市场一个模型 + 按企业类型分组（如制造业、服务业等），每类企业一个专门模型。

本报告总结 **方法一：统一模型** 和 **方法二：独立模型** 的实现与效果对比。

---

## 2. 方法一：统一模型（市场+企业共用一个模型）

### 2.1 数据来源与特征

- **数据来源**：
  - 全市场清洗后负荷长表：`processed/load_data/market_load_cleaned.parquet` → 特征化为 `processed/features_engineered/load/market_features.parquet`
  - 企业清洗后负荷长表：`processed/load_data/company_load_cleaned.parquet` → 特征化为 `processed/features_engineered/load/company_features.parquet`

- **统一特征（数值特征 + 来源标记）**：
  - 时间特征：`time_point, year, month, day, weekday, is_weekend, day_of_year, week_of_year, is_holiday, season, hour, minute, peak_valley_flat, is_workday`
  - 滞后特征：`lag_1d, lag_7d`
  - 滚动特征：`rolling_mean_7d, rolling_std_7d, rolling_max_7d, rolling_min_7d, rolling_median_7d, rolling_mean_30d, rolling_std_30d, rolling_max_30d, rolling_min_30d, rolling_median_30d`
  - 来源标记：`is_market`（1=统调样本，0=企业样本）

- **目标变量**：`load`
  - 对统调样本：单位为 MW 级，量级约 3 万 ~ 16 万；
  - 对企业样本：单位为 MW（或 MWh/15min 折算），当前数据在 -9.23 ~ 27.97 左右。

### 2.2 训练与归一化策略

配置文件：`configs/training/load_unified_model.yaml`

- `val_ratio = 0.2`：按时间顺序划分 80% 训练集 + 20% 验证集；
- `max_samples = 2_000_000`：为防止内存溢出，从约 1,264 万条样本中随机采样 200 万条参与训练；
- `normalize_target = true`：启用目标归一化（市场与企业使用不同缩放系数）：
  - 统调样本：`y_scaled = load / 100000.0`
  - 企业样本：`y_scaled = load / 10.0`
  - 模型训练在 `y_scaled` 空间进行，预测后再按对应样本的缩放系数反归一化回原始量纲。

- LightGBM 关键超参：
  - `learning_rate = 0.02`
  - `num_leaves = 127`
  - `feature_fraction = 0.8`
  - `bagging_fraction = 0.9`
  - `bagging_freq = 4`
  - `max_depth = -1`
  - `n_estimators = 2000`，并启用了 `early_stopping_rounds = 100`

### 2.3 统一模型评估结果

> 评估脚本：`scripts/training/eval_unified_lgbm.py`  
> 结果文件：`outputs/metrics/load/unified_lgbm_eval_by_group.csv`

#### 2.3.1 整体验证集指标

| 指标    | 统一 LightGBM（Overall） |
|--------|--------------------------|
| MAE    | 11.72                    |
| RMSE   | 273.18                   |
| MAPE\* | 555.08%                  |

> \* MAPE 在企业样本上受极小负荷值影响，会被放大，需结合分组结果解读。

#### 2.3.2 分组评估：统调 vs 企业

| 分组        | MAE      | RMSE     | MAPE    |
|------------|----------|----------|---------|
| 统调（market_only） | 4253.79  | 5216.48  | 4.42%   |
| 企业（company_only） | 0.053    | 0.211    | 556.59% |

**观察**：
- 在"统调样本"上，统一模型可以达到 **4.42% 的 MAPE**，RMSE 也优于简单的 lag\_1d 基线，是一个可用的首版结果；
- 在"企业样本"上，统一模型在绝对误差上表现良好（MAE ≈ 0.053），但由于存在大量极小负荷值，MAPE 指标会被放大到几百个百分点，不适合作为单一决策依据。

---

## 3. 方法二：独立模型（市场和企业分别训练）

### 3.1 数据来源与特征

- **市场模型**：
  - 仅使用市场特征：`processed/features_engineered/load/market_features.parquet`
  - 特征：时间特征、滞后特征、滚动特征（26个数值特征）
  - 目标变量：市场负荷（MW级，约 3 万 ~ 16 万）

- **企业模型**：
  - 仅使用企业特征：`processed/features_engineered/load/company_features.parquet`
  - 特征：时间特征、滞后特征、滚动特征（26个数值特征）
  - 目标变量：企业负荷（MW级，约 -9.23 ~ 27.97）

### 3.2 训练与归一化策略

配置文件：`configs/training/load_independent_model.yaml`

- `val_ratio = 0.2`：按时间顺序划分 80% 训练集 + 20% 验证集；
- **市场模型**：
  - 训练样本数：84,172（验证集：21,044）
  - `normalize_target = true`：`y_scaled = load / 100000.0`
- **企业模型**：
  - 训练样本数：10,034,086（验证集：2,508,522）
  - `normalize_target = true`：`y_scaled = load / 10.0`
  - 注意：企业数据量巨大，未使用 `max_samples` 限制（使用全部数据）

- LightGBM / XGBoost 超参：与方法一相同

### 3.3 独立模型评估结果

#### 3.3.1 市场独立模型结果

| 模型      | MAE      | RMSE     | MAPE    |
|----------|----------|----------|---------|
| LightGBM | 4765.96  | 6931.19  | 4.27%   |
| XGBoost  | 4995.11  | 7198.24  | 4.44%   |

**观察**：
- 独立市场 LightGBM 模型的 MAPE（4.27%）**略优于统一模型中的市场部分**（4.42%）
- 独立市场 XGBoost 模型的 MAPE（4.44%）与统一模型中的市场部分（4.42%）**非常接近**
- LightGBM 在 RMSE 上略优于 XGBoost（6931.19 vs 7198.24）

#### 3.3.2 企业独立模型结果

| 模型      | MAE      | RMSE     | MAPE\*   |
|----------|----------|----------|----------|
| LightGBM | 0.057    | 0.247    | 609.68%  |
| XGBoost  | 0.060    | 0.264    | 727.09%  |

> \* MAPE 受极小负荷值影响，会被放大，需谨慎解读。

**观察**：
- 独立企业 LightGBM 模型的绝对误差（MAE ≈ 0.057）与统一模型中的企业部分（MAE ≈ 0.053）**非常接近**
- 独立企业 XGBoost 模型的绝对误差（MAE ≈ 0.060）略高于 LightGBM
- 企业模型的 MAPE 指标仍然受极小负荷值影响，高达数百个百分点，**不适合作为单一决策依据**

---

## 4. 方法一 vs 方法二对比总结

### 4.1 市场负荷预测对比

| 方法        | 模型      | MAE      | RMSE     | MAPE    |
|------------|----------|----------|----------|---------|
| **方法一（统一）** | LightGBM | 4253.79  | 5216.48  | 4.42%   |
| **方法二（独立）** | LightGBM | 4765.96  | 6931.19  | **4.27%** |
| **方法二（独立）** | XGBoost  | 4995.11  | 7198.24  | 4.44%   |

**结论**：
- 独立市场 LightGBM 模型在 **MAPE 上略优于统一模型**（4.27% vs 4.42%），但在 RMSE 上略差（6931.19 vs 5216.48）
- 独立模型的优势：**避免了企业数据对市场模型的影响，训练更专注**
- 统一模型的优势：**可能通过共享特征学习，在 RMSE 上表现更好**

### 4.2 企业负荷预测对比

| 方法        | 模型      | MAE      | RMSE     | MAPE\*   |
|------------|----------|----------|----------|----------|
| **方法一（统一）** | LightGBM | 0.053    | 0.211    | 556.59%  |
| **方法二（独立）** | LightGBM | 0.057    | 0.247    | 609.68%  |
| **方法二（独立）** | XGBoost  | 0.060    | 0.264    | 727.09%  |

> \* MAPE 受极小负荷值影响，需谨慎解读。

**结论**：
- 统一模型在企业负荷预测的 **绝对误差上略优于独立模型**（MAE: 0.053 vs 0.057）
- 独立企业模型避免了市场数据的影响，但可能因为数据量巨大（1254万样本）而训练时间更长
- 两种方法在企业负荷预测上的差异**相对较小**，都受 MAPE 指标不稳定性的影响

### 4.3 整体评价

#### 优势对比

**方法一（统一模型）的优势**：
1. **单一模型**：只需训练和维护一个模型，部署简单
2. **共享学习**：可能通过共享特征学习，在 RMSE 上表现更好（市场：5216.48 vs 6931.19）
3. **数据利用**：充分利用所有数据，可能学到跨市场和企业的一般规律

**方法二（独立模型）的优势**：
1. **专注性**：市场和企业模型各自专注，不受对方数据影响
2. **灵活性**：可以针对市场和企业分别调优超参数
3. **可解释性**：模型更易解释，市场模型专门针对市场，企业模型专门针对企业
4. **MAPE 表现**：独立市场模型在 MAPE 上略优（4.27% vs 4.42%）

#### 推荐建议

1. **对于市场负荷预测**：
   - 如果更关注 **MAPE**，推荐使用 **方法二（独立市场 LightGBM）**（4.27%）
   - 如果更关注 **RMSE**，推荐使用 **方法一（统一模型）**（5216.48）

2. **对于企业负荷预测**：
   - 两种方法在绝对误差上差异很小（MAE: 0.053 vs 0.057）
   - 由于 MAPE 指标不稳定，建议**重点关注 MAE 和 RMSE**
   - 统一模型略优，但差异不大

3. **实际部署建议**：
   - **方法一**：适合需要快速部署、维护成本低的场景
   - **方法二**：适合需要精细调优、对预测精度要求更高的场景

---

## 5. 后续工作建议

1. **方法三（按企业类型分组）**：可以进一步探索按企业类型（如制造业、服务业等）分组建模，可能进一步提升企业负荷预测精度

2. **超参数调优**：对方法二的两个独立模型分别进行超参数调优，可能进一步提升性能

3. **特征工程优化**：针对市场和企业数据的特点，分别设计更合适的特征

4. **集成方法**：可以尝试将方法一和方法二的预测结果进行集成，可能获得更好的效果

5. **评估指标优化**：针对企业负荷预测中 MAPE 不稳定的问题，考虑使用其他评估指标（如 sMAPE、MASE 等）

---

## 6. 文件清单

### 方法一（统一模型）
- 训练脚本：`scripts/training/train_unified_lgbm.py`, `scripts/training/train_unified_xgboost.py`
- 配置文件：`configs/training/load_unified_model.yaml`
- 评估脚本：`scripts/training/eval_unified_lgbm.py`
- 模型文件：`models/load_models/unified_load_lgbm.txt`
- 评估结果：`outputs/metrics/load/unified_lgbm_metrics.csv`, `outputs/metrics/load/unified_lgbm_eval_by_group.csv`

### 方法二（独立模型）
- 训练脚本：
  - 市场：`scripts/training/train_market_only_lgbm.py`, `scripts/training/train_market_only_xgboost.py`
  - 企业：`scripts/training/train_company_only_lgbm.py`, `scripts/training/train_company_only_xgboost.py`
- 配置文件：`configs/training/load_independent_model.yaml`
- 模型文件：
  - 市场：`models/load_models/market_only_load_lgbm.txt`, `models/load_models/market_only_load_xgboost.json`
  - 企业：`models/load_models/company_only_load_lgbm.txt`, `models/load_models/company_only_load_xgboost.json`
- 评估结果：
  - 市场：`outputs/metrics/load/market_only_lgbm_metrics.csv`, `outputs/metrics/load/market_only_xgboost_metrics.csv`
  - 企业：`outputs/metrics/load/company_only_lgbm_metrics.csv`, `outputs/metrics/load/company_only_xgboost_metrics.csv`

---

**报告生成时间**：2026-01-28  
**数据范围**：2023-2025年市场和企业负荷数据  
**特征工程**：时间特征、滞后特征、滚动特征、温度特征（市场）
