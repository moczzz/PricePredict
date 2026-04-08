# 长周期小时级日前电价模型交付包

本文件夹提供两种使用方式：

- **仅预测（不训练）**：别人只需要准备最近一段历史数据（建议 ≥30 天，最低能覆盖 30 天特征），即可加载你已保存好的模型，预测未来 3 个月每个小时的 `price_da_pred`。
- **更新模型（训练+保存）**：别人提供全量数据（或更长历史），按你项目的“D-5 12:00 截断”规则更新模型，并保存新版本模型与对应指标。

## 1. 文件结构

- `predict_only_longcycle_hourly.py`：加载已保存模型进行预测（不训练）
- `update_models_longcycle_hourly.py`：用数据更新模型，保存新模型版本与指标
- `export_existing_models.py`：将项目现有模型导出到本交付包的 `models/`（可选）
- `manifest.json`：模型与数据字段约定（由你维护/由导出脚本生成）
- `models/`：存放模型文件（可选，推荐导出后一起交付）
- `metrics/`：每次更新模型的指标留档（自动生成）
- `predictions/`：预测输出（自动生成）

## 2. 输入数据要求（别人需要准备什么）

### 2.1 预测模式（predict-only）

需要一份历史小时级数据文件（CSV 或 Parquet），至少包含：

- 时间列：`datetime`（可配置）
- 日前电价列：默认 `日前电价`（可配置；若你的数据列名乱码，脚本也提供候选列名自动匹配）

建议历史长度：

- **最低**：能支持特征计算的窗口（约 30 天 ≈ 720 条小时点）
- **推荐**：≥ 6 个月（预测更稳）

### 2.2 更新模式（update-models）

需要全量历史（越长越好），同样包含 `datetime` 与目标列（日前电价）。

训练会遵循你项目约束：

- 训练数据按 **预测参考日 D** 截断到 **D-5 12:00**

## 3. 快速开始

先（可选）把项目现有模型导出到交付包 `models/`：

```bash
python price_longcycle_hourly_bundle/export_existing_models.py
```

### 3.1 仅预测（加载已保存模型）

```bash
python price_longcycle_hourly_bundle/predict_only_longcycle_hourly.py ^
  --history "processed/price_data/price_cleaned.parquet" ^
  --horizon_months 3
```

- **模型来源**：默认读取 `price_longcycle_hourly_bundle/models/current/`（建议先运行导出脚本或先运行一次更新脚本生成 current）。

输出会写入：`price_longcycle_hourly_bundle/predictions/`

### 3.2 更新模型（训练+保存+记录指标）

```bash
python price_longcycle_hourly_bundle/update_models_longcycle_hourly.py ^
  --data "processed/price_data/price_cleaned.parquet" ^
  --reference_date "2025-12-01" ^
  --horizon_months 3
```

会生成：

- 新版本模型：`price_longcycle_hourly_bundle/models/versions/<timestamp>/...`
- 指标留档：`price_longcycle_hourly_bundle/metrics/metrics_<timestamp>.csv` 与 `metrics_history.csv`
- 预测输出：`price_longcycle_hourly_bundle/predictions/...`

## 4. 指标说明

- `MAE/RMSE/MAPE`：按验证集（按时间切分）计算，MAPE 单位为百分比。
- `metrics_history.csv`：每次更新模型都会追加一行（可追溯）。

## 5. 交付给别人的最小清单（建议）

如果对方只需要“加载模型做预测”，建议你把以下内容一起打包给他：

- `price_longcycle_hourly_bundle/manifest.json`
- `price_longcycle_hourly_bundle/predict_only_longcycle_hourly.py`
- `price_longcycle_hourly_bundle/models/current/`（4个 `*.txt` 模型文件）
- `price_longcycle_hourly_bundle/README.md`

如果对方还要“用全量数据更新模型”，再加上：

- `price_longcycle_hourly_bundle/update_models_longcycle_hourly.py`
- `price_longcycle_hourly_bundle/metrics/`（会自动生成）


