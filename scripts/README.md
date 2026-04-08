# 脚本目录

存放可执行的脚本文件。建议在项目根目录下运行（如 `python scripts/checks/check_data_structure.py`），脚本内通过 `project_root` 解析项目根路径。

## 子目录说明

| 目录 | 说明 |
|------|------|
| **data_processing** | 数据处理：负荷数据加工、企业名称/地址提取、气温获取与匹配等 |
| **feature_engineering** | 特征工程：负荷特征构建、宽表生成与合并、企业聚类、聚类写入宽表等 |
| **training** | 模型训练与预测：市场/企业/统一模型训练（LGBM/XGBoost）、market-only 预测等 |
| **evaluation** | 评估：数据划分日期检查、特征重要性可视化等 |
| **visualization** | 可视化：负荷特征摘要图等 |
| **checks** | 检查脚本：数据文件结构、处理结果、宽表批次、气温匹配清单等 |
| **setup** | 项目初始化：创建目录结构等 |
| **verification** | 验证脚本：企业特征工程结果、气温匹配结果等 |