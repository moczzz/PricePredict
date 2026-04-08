# 电价预测 Web端（长周期 + 短周期）

本 Web 端接入：

- **长期预测**：`price_longcycle_hourly_bundle/predict_only_longcycle_hourly.py`
- **短周期 D+1～D+4（96 小时）**：`price_shortterm_cutoff_relative_bundle/predict_only_shortterm_cutoff_relative.py`
- **方向性（日前 vs 实时，默认纯电价特征）**：`price_da_vs_rt_bundle/predict_only_da_vs_rt.py`（支持 parquet / csv / 多 sheet xlsx）

「模型训练」内含三个子页：长周期 LightGBM、短周期 XGB stacked、方向性 日前vs实时。

## 1. 安装依赖

在项目根目录（`powerpredict/` 或你本地的项目文件夹）执行：

```bash
pip install -r requirements.txt
```

> 需要的核心依赖：`streamlit`、`plotly`、`lightgbm`、`xgboost`、`pandas`、`holidays`、`scikit-learn`、`joblib` 等。

## 2. 启动 Web

在项目根目录执行：

```bash
streamlit run webapp/app.py
```

启动后，浏览器会打开本地地址（通常是 `http://localhost:8501`）。

## 3. 长期预测（1~3个月）怎么用

### 3.1 准备输入历史数据

支持上传文件或填写路径（相对项目根目录/绝对路径）。

输入数据支持：**CSV / Parquet / XLSX**。

其中 XLSX 会在 Web 里选择 sheet/列名后，自动转换为 CSV 再调用 bundle 脚本。

输入数据至少包含：

- 时间列：`datetime`（可在 `price_longcycle_hourly_bundle/manifest.json` 中看到默认约定）
- 目标列（日前电价）：脚本会按候选列名自动匹配，默认候选包括：
  - `日前电价`
  - `day_ahead_price`
  - `price_da_true`

历史长度建议：

- **推荐**：≥ 30 天（manifest 中的建议窗口）
- **更稳**：≥ 6 个月

### 3.2 确保模型文件存在

默认使用：

- `price_longcycle_hourly_bundle/models/current/`

目录下需要有 4 个模型文件（workday/saturday/sunday/holiday）。

如果你还没把模型导入到交付包，可以先执行（可选）：

```bash
python price_longcycle_hourly_bundle/export_existing_models.py
```

### 3.3 配置预测参数并运行

在页面里：

- 选择 **预测月数**：1 / 2 / 3
- 选择 **预测起点**：默认今天 00:00（不选也可以）
- 点击 **开始预测**

运行结束后，你会得到：

- 预测折线图（逐小时 `price_da_pred`）
- 预测明细表（前 200 行）
- 预测 CSV 下载按钮

## 4. 输出文件在哪里

为了便于 Web 重复运行，本 Web 会把每次预测输出保存到：

- `webapp/.cache/runs/longcycle_pred_YYYYmmdd_HHMMSS.csv`

你也可以直接用 bundle 脚本输出到：

- `price_longcycle_hourly_bundle/predictions/`

## 5. 常见问题

### 5.1 点击开始预测后报“缺少模型文件”

请检查：

- `price_longcycle_hourly_bundle/models/current/` 是否存在 4 个 `*.txt` 文件
- 或在页面里手动填写正确的 `模型目录`

### 5.2 预测结果为空或明显异常

常见原因：

- 历史数据太短（不足以计算 7/14/28 天滞后与滚动特征）
- 时间列/目标列名称不匹配（可查看 `price_longcycle_hourly_bundle/manifest.json` 的字段约定）

## 6. 方向性预测（日前 vs 实时，D+1～D+4）

在 **「方向性 日前vs实时」** 标签页：

- 上传或填写 **`parquet` 宽表**，或 **`csv` / `xlsx`**（与 `train_da_vs_rt` 相同加载逻辑：多工作表「日前」「实时」或单表含两列）
- 可选展开 **Excel 解析**（表头行、跳行，与全市场模板一致）
- 可选按 **date** 指定一行；不指定则用最后一行
- 选择 LGB / XGB / 两者；默认模型目录为 `price_da_vs_rt_bundle/models/current/`

输出为各 horizon 的概率与 0/1 分类，页面提供分组柱状图与 CSV 下载。

## 7. 短周期预测（D+1～D+4，96h 电价）

在 **「短周期 D+1~D+4」** 标签页：

- 上传或填写历史数据（与长期相同，支持 Excel 跳行）
- 选择 **参考日 D**（必填）
- 可选填写模型目录（默认 `price_shortterm_cutoff_relative_bundle/models/current/`）
- 需该目录下存在：`meta.json`、`stage1_model.json`、`stage2_ridge.joblib`、`bias_table_dplus1_dplus2.csv`

输出保存至 `webapp/.cache/runs/shortterm_pred_*.csv`，页面可下载并查看 96 点曲线。

## 8. Web 一键训练/更新模型

**长周期（「模型训练 → 长周期 LightGBM」）**

- 训练数据：CSV/Parquet/XLSX 或路径；参考日 D 用于 **D-5 12:00** 截断。
- 更新：`price_longcycle_hourly_bundle/models/current/`（4 个日型模型）、`metrics_history.csv` 等。

**短周期（「模型训练 → 短周期 XGB stacked」）**

- 训练数据：同上；脚本按 reference_date **6:2:2** 划分，需足够历史（可用参考日 ≥ 50）。
- 高级参数可在折叠区改 `latency_days`、`cutoff_hour`、`OOF` 折数。
- 更新：`price_shortterm_cutoff_relative_bundle/models/current/`；指标 CSV 在 `price_shortterm_cutoff_relative_bundle/metrics/`。

**方向性（「模型训练 → 方向性 日前vs实时」）**

- 训练数据：**不上传且路径留空** 时使用项目内 `data/2023-2025全市场电价数据.xlsx`（纯电价特征）；也可上传 **`parquet` 宽表** 或 **`csv`/`xlsx` 电价**。
- 更新：`price_da_vs_rt_bundle/models/current/`；`metrics/` 下生成 `price_da_vs_rt_val_metrics.csv` 与 `price_da_vs_rt_test_metrics.csv`；并写入 `prediction_table_da_vs_rt_price_only.parquet`（可用脚本参数关闭）。

