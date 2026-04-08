# 负荷与电价预测项目 - 代码架构设计

**版本**: v1.0 - 初始架构设计  
**更新日期**: 2026-01-19  
**项目类型**: 离线机器学习预测系统

---

## 1. 项目目标

1. **负荷预测（回归）**：预测 D+1 至 D+7 日 96 个时段统调负荷，目标准确率 ≥ 95%。  
2. **电价预测（回归+分类）**：预测 D+1 至 D+7 日 96 个时段统一结算电价，目标 1-MAPE ≥ 85%。  
3. **方向性预测（分类）**：预测日前电价vs实时电价的相对高低，目标准确率 ≥ 75%。  
4. **端到端流水线**：原始数据 → 清洗 → 综合宽表 → 特征工程 → 划分归一化 → 训练 → 评估。

---

## 2. 目录结构（已创建）

详细目录结构说明请参考 [目录结构说明.md](../目录结构说明.md)

```
powerpredict/
├── data/                         # 数据目录
│   ├── raw/                      # 原始Excel数据
│   ├── external/                 # 外部数据（气温、天气等）
│   └── interim/                  # 中间处理数据
│
├── processed/                    # 预处理与特征工程产物
│   ├── load_data/                # 负荷数据处理结果
│   ├── price_data/               # 电价数据处理结果
│   ├── merged_data/              # 合并后的综合宽表
│   └── features_engineered/     # 特征工程结果
│       ├── load/                 # 负荷预测特征
│       └── price/                # 电价预测特征
│
├── model_data_ready/             # 已归一化的模型输入 + 元数据
│   ├── load/                     # 负荷预测模型数据
│   ├── price/                    # 电价预测模型数据
│   └── direction/                # 方向性预测模型数据
│
├── models/                       # 训练好的模型
│   ├── load_models/              # 负荷预测模型
│   ├── price_models/             # 电价预测模型
│   ├── direction_models/         # 方向性预测模型
│   └── ensemble/                 # 融合模型
│
├── outputs/                      # 预测结果 / 指标 / 报告
│   ├── predictions/              # 预测结果
│   ├── metrics/                  # 评估指标
│   ├── reports/                  # 评估报告
│   └── visualizations/          # 可视化结果
│
├── src/                          # 核心代码模块
│   ├── data/                     # 数据处理模块
│   ├── features/                 # 特征工程模块
│   ├── models/                   # 模型模块
│   ├── training/                 # 训练模块
│   ├── evaluation/               # 评估模块
│   └── utils/                    # 工具模块
│
├── scripts/                      # 执行脚本
│   ├── data_processing/          # 数据处理脚本
│   ├── feature_engineering/      # 特征工程脚本
│   ├── training/                 # 训练脚本
│   └── evaluation/              # 评估脚本
│
├── configs/                      # 配置文件
│   ├── data/                     # 数据配置
│   ├── features/                 # 特征配置
│   ├── models/                   # 模型配置
│   ├── config.yaml               # 主配置文件
│   └── paths.yaml                # 路径配置
│
├── notebooks/                    # Jupyter 笔记本
│   ├── data_exploration/         # 数据探索
│   ├── feature_analysis/         # 特征分析
│   ├── model_development/        # 模型开发
│   └── results_visualization/    # 结果可视化
│
├── logs/                         # 日志目录
├── tests/                        # 测试目录
│   ├── unit/                     # 单元测试
│   └── integration/              # 集成测试
│
├── 项目规划文档/                 # 项目规划相关文档
├── 环境配置文档/                 # 环境配置相关文档
├── 技术文档/                     # 技术架构相关文档
│
├── environment.yml               # Conda环境配置
├── requirements.txt              # Python依赖
└── README.md                     # 项目说明
```

---

## 3. 核心模块设计

### 3.1 数据处理模块 (src/data/)

- **data_loader.py**：从Excel文件加载原始数据
- **data_processor.py**：数据清洗、缺失值处理、异常值检测
- **data_validator.py**：数据质量检查和验证

### 3.2 特征工程模块 (src/features/)

- **time_features.py**：日期、时段、峰谷平、节假日等时间特征
- **lag_features.py**：指定列的天级滞后特征（1-7天）
- **rolling_features.py**：滚动均值/标准差/最大/最小（7天/30天窗口）
- **domain_features.py**：
  - 负荷预测：企业类型特征、天气特征（如可获取）
  - 电价预测：供需缺口、新能源渗透率、检修特征等业务特征

### 3.3 模型模块 (src/models/)

- **load_model.py**：负荷预测模型（LightGBM/XGBoost/深度学习）
- **price_model.py**：电价预测模型（LightGBM/XGBoost/深度学习）
- **direction_model.py**：方向性预测模型（分类器）

### 3.4 训练模块 (src/training/)

- **trainer.py**：单/多模型训练，早停与日志记录

### 3.5 评估模块 (src/evaluation/)

- **metrics.py**：MAPE、RMSE、MAE、R²、准确率等评估指标
- **evaluator.py**：峰谷平与日期分析，报告生成

### 3.6 工具模块 (src/utils/)

- **config.py**：YAML 配置加载
- **logger.py**：loguru 日志
- **io_utils.py**：统一的 CSV/Parquet/PKL/JSON 读写

---

## 4. 数据流程

```
原始数据 (data/)
    ↓
[01_process_data.py]
    - 加载Excel数据
    - 数据清洗和验证
    - 输出：processed/load_data/, processed/price_data/
    ↓
[02_build_features.py]
    - 时间特征
    - 滞后特征
    - 滚动特征
    - 业务特征
    - 输出：processed/features_engineered/
    ↓
[03_prepare_dataset.py]
    - 合并特征
    - 数据集划分（train/val/test）
    - 特征归一化
    - 输出：model_data_ready/
    ↓
[04_train_model.py]
    - 训练负荷预测模型
    - 训练电价预测模型
    - 训练方向性预测模型
    - 输出：models/
    ↓
[05_evaluate_model.py]
    - 模型评估
    - 生成报告
    - 输出：outputs/
```

---

## 5. 模型架构

### 5.1 负荷预测模型

**基线模型**：
- 类型日均值

**机器学习模型**：
- LightGBM回归
- XGBoost回归

**深度学习模型**（可选）：
- LSTM/GRU
- Transformer（Informer/Autoformer）

**融合策略**：
- Stacking
- 加权平均

### 5.2 电价预测模型

**机器学习模型**：
- LightGBM回归
- XGBoost回归

**深度学习模型**（可选）：
- Transformer（Informer/Autoformer）
- 双塔结构（时序塔 + 静态特征塔）

**融合策略**：
- Stacking
- 加权平均

### 5.3 方向性预测模型

**分类模型**：
- LightGBM分类器
- 深度神经网络 + Focal Loss

**输出**：
- 日前电价 > 实时电价的概率
- 实时电价 > 日前电价的概率

---

## 6. 配置说明

主配置文件: `configs/config.yaml`

可配置项包括：

- 数据路径
- 数据列过滤和缺失值填充策略
- 特征工程参数
- 数据划分（训练集/验证集/测试集）
- 模型超参数
- 训练配置
- 评估指标

---

## 7. 开发计划

### 阶段1：数据处理与特征工程（2周）

- [ ] 数据加载模块
- [ ] 数据清洗模块
- [ ] 时间特征工程
- [ ] 滞后特征工程
- [ ] 滚动特征工程
- [ ] 业务特征工程

### 阶段2：模型开发（1周）

- [ ] 负荷预测基线模型（类型日均值）
- [ ] 负荷预测LightGBM模型
- [ ] 电价预测LightGBM模型
- [ ] 方向性预测分类模型

### 阶段3：模型优化（1周）

- [ ] 超参数优化（Optuna）
- [ ] 模型融合
- [ ] 特征重要性分析

### 阶段4：评估与报告（1周）

- [ ] 完整评估报告
- [ ] 误差分析
- [ ] 可视化结果

---

## 8. 技术栈

- **数据处理**：pandas, numpy, openpyxl, pyarrow
- **机器学习**：lightgbm, xgboost, scikit-learn
- **深度学习**：PyTorch（可选）
- **配置管理**：pyyaml
- **日志**：loguru
- **可视化**：matplotlib, seaborn
- **开发工具**：Jupyter Notebook

---

**文档版本**: v1.0  
**更新日期**: 2026-01-19
