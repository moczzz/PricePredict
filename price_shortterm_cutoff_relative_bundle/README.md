# 短周期日前电价（cutoff-relative stacked）交付包

对应项目内脚本：

- 预测：`scripts/predict_price_xgb_cutoff_relative_combined.py`
- 训练：`scripts/training/train_price_xgb_shortterm_hourly_cutoff_relative_stacked_6_2_2.py`

本目录将**训练、预测、模型约定与说明**打包在一起，用法与 `price_longcycle_hourly_bundle` 类似。

## 1. 模型说明

| 组件 | 作用 |
|------|------|
| **Stage1** `stage1_model.json` | XGBoost，对 `log1p(日前电价)` 回归，输出 96 小时基线预测 |
| **Stage2** `stage2_ridge.joblib` | Ridge 残差模型，仅在 **D+3、D+4**（`horizon_day >= 3`）上修正 Stage1 |
| **Bias 表** `bias_table_dplus1_dplus2.csv` | 在 **D+1、D+2** 上按 `meta.json` 中 `selected_bias_keys` 做小幅偏置校准 |
| **meta.json** | `latency_days`、`cutoff_hour`、`base_feature_cols`、bias 键等 |

**信息截止**：与训练一致，参考日 \(D\) 对应数据截止为 **D−5 日 12:00**（由 `src.utils.data_latency.compute_d_minus_cutoff` 计算）。

**预测窗口**：参考日 \(D\) 的决策给出 **D+1 日 0 点起连续 96 小时**（D+1～D+4）日前电价点预测。

## 2. 目录结构

```
price_shortterm_cutoff_relative_bundle/
├── manifest.json
├── README.md
├── predict_only_shortterm_cutoff_relative.py   # 仅预测
├── train_shortterm_cutoff_relative_stacked.py  # 训练并写入 models/
├── export_existing_models.py                   # 从项目 models/.../current 复制到本包
├── models/
│   ├── current/                                # 当前使用模型（4 个文件齐全方可预测）
│   └── versions/<timestamp>/                   # 训练脚本自动生成版本快照
├── predictions/                                # 默认预测输出
└── metrics/                                    # 默认训练指标 CSV
```

## 3. 依赖环境

在项目根目录（与 `src/` 同级）执行：

```bash
pip install -r requirements.txt
```

需要：`pandas`、`numpy`、`xgboost`、`scikit-learn`、`joblib`、`holidays` 等（与主项目一致）。

## 4. 从已有项目模型导出到本包（推荐先做）

若主仓库里已有完整 `models/price_models/xgb_shortterm_hourly_cutoff_relative_stacked/current/`（含 **`stage2_ridge.joblib`**）：

```bash
python price_shortterm_cutoff_relative_bundle/export_existing_models.py
```

将复制：`meta.json`、`stage1_model.json`、`stage2_ridge.joblib`、`bias_table_dplus1_dplus2.csv` → `price_shortterm_cutoff_relative_bundle/models/current/`。

> **说明**：若仓库里 `current/` 只有 Stage1 + Bias、**没有** `stage2_ridge.joblib`，导出会报错。请先完成一次训练（下一节），或从其它环境拷贝完整 `current/`。

## 5. 训练（生成/更新模型）

在项目根目录：

```bash
python price_shortterm_cutoff_relative_bundle/train_shortterm_cutoff_relative_stacked.py ^
  --data processed/price_data/price_cleaned.parquet ^
  --latency_days 5 ^
  --cutoff_hour 12
```

常用参数：

- `--time_col` / `--target_col`：列名；不填则自动匹配（见 `manifest.json` 候选）
- `--reference_start` / `--reference_end`：限制参考日范围（可选）
- `--out_model_root`：默认已指向本包 `price_shortterm_cutoff_relative_bundle/models`
- `--out_metrics_dir`：默认 `price_shortterm_cutoff_relative_bundle/metrics`

训练要求：可用参考日数量 **≥ 50**（脚本内检查），且数据需覆盖 cutoff 前足够历史（建议 **≥ 30 天** 连续小时点，以满足滚动/分位数特征）。

输出：

- `models/versions/<时间戳>/` 与 `models/current/`
- `metrics/xgb_shortterm_hourly_cutoff_relative_stacked_6_2_2_metrics_<时间戳>.csv`

## 6. 仅预测（不训练）

```bash
python price_shortterm_cutoff_relative_bundle/predict_only_shortterm_cutoff_relative.py ^
  --history processed/price_data/price_cleaned.parquet ^
  --reference_date 2025-12-01
```

- `--model_dir`：可指向其它目录；**默认**为本包 `models/current`
- `--out`：不填则写入 `price_shortterm_cutoff_relative_bundle/predictions/`，自动命名

**输入数据要求**：

- 小时级表，含时间与日前电价列；
- **必须包含 cutoff 时刻整点**及此前滞后/滚动所需历史（与 `meta.json` 中 `latency_days`、`cutoff_hour` 一致）；
- 若未来 96 小时在数据中有真实值，输出会多一列 `price_da_true` 便于对比。

## 7. 交付给第三方的最小文件清单

仅推理：

- `manifest.json`
- `predict_only_shortterm_cutoff_relative.py`
- `models/current/`（4 个文件齐全）
- `README.md`

训练能力一并交付时，再加上：

- `train_shortterm_cutoff_relative_stacked.py`
- `export_existing_models.py`（可选，用于从主项目同步模型）

## 8. 与主项目脚本的关系

| 本包 | 主项目 |
|------|--------|
| `predict_only_shortterm_cutoff_relative.py` | `scripts/predict_price_xgb_cutoff_relative_combined.py`（默认路径改为本包 `models/current`） |
| `train_shortterm_cutoff_relative_stacked.py` | `scripts/training/train_price_xgb_shortterm_hourly_cutoff_relative_stacked_6_2_2.py`（默认输出改为本包目录） |

主项目中的脚本可继续保留，便于在 `scripts/` 下统一跑批；本包便于**单独拷贝目录**交付。
