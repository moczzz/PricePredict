#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
根据项目规划创建目录结构
"""
import os
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent


def create_directory_structure():
    """创建项目目录结构"""
    
    base_path = project_root
    
    # 定义目录结构
    directories = [
        # 数据目录
        'data/raw',                    # 原始Excel数据
        'data/external',               # 外部数据（气温、天气等）
        'data/interim',                # 中间处理数据
        
        # 处理后的数据目录
        'processed/load_data',         # 负荷数据处理结果
        'processed/price_data',        # 电价数据处理结果
        'processed/merged_data',       # 合并后的综合宽表
        'processed/features_engineered',  # 特征工程结果
        'processed/features_engineered/load',  # 负荷预测特征
        'processed/features_engineered/price',  # 电价预测特征
        
        # 模型数据准备目录
        'model_data_ready/load',       # 负荷预测模型数据
        'model_data_ready/price',      # 电价预测模型数据
        'model_data_ready/direction',  # 方向性预测模型数据
        
        # 模型目录
        'models/load_models',          # 负荷预测模型
        'models/price_models',          # 电价预测模型
        'models/direction_models',      # 方向性预测模型
        'models/ensemble',              # 融合模型
        
        # 输出目录
        'outputs/predictions/load',     # 负荷预测结果
        'outputs/predictions/price',    # 电价预测结果
        'outputs/predictions/direction',  # 方向性预测结果
        'outputs/metrics/load',         # 负荷预测指标
        'outputs/metrics/price',        # 电价预测指标
        'outputs/metrics/direction',    # 方向性预测指标
        'outputs/reports/load',         # 负荷预测报告
        'outputs/reports/price',        # 电价预测报告
        'outputs/reports/direction',    # 方向性预测报告
        'outputs/visualizations',       # 可视化结果
        
        # 源代码目录
        'src/data',                    # 数据处理模块
        'src/features',                # 特征工程模块
        'src/models',                  # 模型模块
        'src/training',                # 训练模块
        'src/evaluation',              # 评估模块
        'src/utils',                   # 工具模块
        
        # 脚本目录
        'scripts/data_processing',     # 数据处理脚本
        'scripts/feature_engineering',  # 特征工程脚本
        'scripts/training',            # 训练脚本
        'scripts/evaluation',          # 评估脚本
        
        # 配置文件目录
        'configs/data',                # 数据配置
        'configs/features',            # 特征配置
        'configs/models',              # 模型配置
        
        # Jupyter笔记本目录
        'notebooks/data_exploration',   # 数据探索
        'notebooks/feature_analysis',   # 特征分析
        'notebooks/model_development',  # 模型开发
        'notebooks/results_visualization',  # 结果可视化
        
        # 日志目录
        'logs',
        
        # 测试目录
        'tests/unit',                  # 单元测试
        'tests/integration',           # 集成测试
        
        # 文档目录（已存在，不创建）
        # '项目规划文档',
        # '环境配置文档',
        # '技术文档',
    ]
    
    # 创建目录
    created_dirs = []
    existing_dirs = []
    
    for dir_path in directories:
        full_path = base_path / dir_path
        if not full_path.exists():
            full_path.mkdir(parents=True, exist_ok=True)
            created_dirs.append(dir_path)
            print(f"[OK] 创建目录: {dir_path}")
        else:
            existing_dirs.append(dir_path)
            print(f"[EXISTS] 目录已存在: {dir_path}")
    
    # 创建README文件
    readme_files = {
        'data/raw/README.md': '# 原始数据目录\n\n存放从电力交易中心导出的原始Excel数据文件。',
        'data/external/README.md': '# 外部数据目录\n\n存放外部数据，如气温数据、天气数据等。',
        'data/interim/README.md': '# 中间数据目录\n\n存放数据处理过程中的中间结果。',
        'processed/README.md': '# 处理后数据目录\n\n存放经过清洗、转换、特征工程后的数据。',
        'model_data_ready/README.md': '# 模型就绪数据目录\n\n存放经过归一化、划分后的模型输入数据。',
        'models/README.md': '# 模型目录\n\n存放训练好的模型文件。',
        'outputs/README.md': '# 输出目录\n\n存放预测结果、评估指标和报告。',
        'src/README.md': '# 源代码目录\n\n存放项目的核心代码模块。',
        'scripts/README.md': '# 脚本目录\n\n存放可执行的脚本文件。',
        'configs/README.md': '# 配置文件目录\n\n存放项目的配置文件。',
        'notebooks/README.md': '# Jupyter笔记本目录\n\n存放用于数据探索和分析的Jupyter笔记本。',
        'logs/README.md': '# 日志目录\n\n存放程序运行日志。',
        'tests/README.md': '# 测试目录\n\n存放单元测试和集成测试代码。',
    }
    
    for file_path, content in readme_files.items():
        full_path = base_path / file_path
        if not full_path.exists():
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(content, encoding='utf-8')
            print(f"[OK] 创建文件: {file_path}")
    
    print("\n" + "=" * 60)
    print("目录结构创建完成")
    print("=" * 60)
    print(f"\n新建目录: {len(created_dirs)} 个")
    print(f"已存在目录: {len(existing_dirs)} 个")
    print(f"创建README文件: {len(readme_files)} 个")


if __name__ == "__main__":
    create_directory_structure()
