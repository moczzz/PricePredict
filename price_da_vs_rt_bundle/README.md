# 日前 vs 实时 · 方向性预测（D+1~D+4）交付包

默认采用 **仅日前/实时电价** 特征（无能源、无气温），与全市场 Excel 模板一致，效果优于旧版「宽表含外生变量」流程。

对应项目内：

- 训练：本包 `train_da_vs_rt.py`（默认从 `data/2023-2025全市场电价数据.xlsx` 构建特征并训练）
- 特征管道：`src/da_vs_rt_price_only.py`（`build_prediction_table_price_only`）
- 数据加载：`src/data/price_data_loader.py`（`load_market_price_data`：多 sheet **日前/实时**、单 sheet 宽表、或 **CSV**）

## 1. 任务说明

对每个 horizon **D+1～D+4**，预测该日 **日前市场日均价** 是否 **高于** **实时市场日均价**（二分类：1=日前更高，0=否则）。

推理输入可以是：

- **原始电价**：`xlsx` / `xls` / `csv`（脚本内自动日聚合与特征工程），或
- **已生成宽表**：`prediction_table_da_vs_rt_price_only.parquet`（与训练列一致）

## 2. 目录结构

```
price_da_vs_rt_bundle/
├── manifest.json
├── README.md
├── predict_only_da_vs_rt.py
├── train_da_vs_rt.py
├── export_existing_models.py
├── models/current/          # 8 个模型文件 + meta.json（训练或导出后）
├── predictions/
└── metrics/
```

## 3. 导出已有模型

```bash
python price_da_vs_rt_bundle/export_existing_models.py
```

从 `models/price_models/` 复制 8 个模型；若存在 `prediction_table_da_vs_rt_price_only.parquet`，会一并写入 `meta.json`（特征列顺序）。

## 4. 训练

```bash
python price_da_vs_rt_bundle/train_da_vs_rt.py
```

默认：`data/2023-2025全市场电价数据.xlsx` → 纯电价特征 → 写入 `models/current/` 与 `metrics/`，并保存 `processed/features_engineered/price/prediction_table_da_vs_rt_price_only.parquet`（可用 `--save_table ""` 关闭）。

其它：

```bash
# 指定原始电价文件（csv / xlsx，多 sheet 含「日前」「实时」）
python price_da_vs_rt_bundle/train_da_vs_rt.py --raw path/to/prices.xlsx --header_row 4 --skip_after_header 1

# 使用已生成的宽表（兼容旧流程）
python price_da_vs_rt_bundle/train_da_vs_rt.py --data processed/features_engineered/price/prediction_table_da_vs_rt_price_only.parquet
```

依赖：`configs/features/price_features_config.yaml`、`configs/data/price_data_config.yaml`、`configs/training/price_model_config.yaml`。

## 5. 仅预测

**从原始电价（推荐）**

```bash
python price_da_vs_rt_bundle/predict_only_da_vs_rt.py ^
  --raw data/2023-2025全市场电价数据.xlsx ^
  --reference_date 2025-12-01
```

**从宽表 Parquet**

```bash
python price_da_vs_rt_bundle/predict_only_da_vs_rt.py ^
  --features processed/features_engineered/price/prediction_table_da_vs_rt_price_only.parquet ^
  --reference_date 2025-12-01
```

- `--reference_date` 为空时取表中 **最后一行**
- `--algo`：`lgb` / `xgb` / `both`（默认 both）
- Excel 解析：`--header_row` / `--skip_after_header`（默认用配置，-1 表示用配置）

## 6. 交付清单

推理最小集：`manifest.json`、`predict_only_da_vs_rt.py`、`models/current/`（含 `meta.json`）、`README.md`。
