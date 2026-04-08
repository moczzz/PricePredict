# 项目依赖说明

## 📦 依赖总览

本项目共需要 **13个核心依赖包**（另有3个可选开发工具包）。

## 🔍 依赖详细说明

### 数据处理核心库

| 包名 | 版本要求 | 用途 | 使用位置 |
|------|---------|------|---------|
| **pandas** | >=1.5.0,<2.3.0 | 数据处理和分析核心库 | 所有数据处理模块 |
| **numpy** | >=1.23.0,<2.0.0 | 数值计算和数组操作 | 数据处理、特征工程、模型 |
| **openpyxl** | >=3.1.0,<3.2.0 | 读取Excel文件（.xlsx格式） | 数据加载模块 |
| **pyarrow** | >=10.0.0,<15.0.0 | 高效的Parquet格式支持 | 数据存储和加载 |

**说明**:
- `pandas` 和 `numpy` 是数据科学的基础库，项目的所有模块都依赖它们
- `openpyxl` 用于读取Excel数据文件
- `pyarrow` 提供高效的列式存储，用于中间数据的保存和加载

### 机器学习和建模

| 包名 | 版本要求 | 用途 | 使用位置 |
|------|---------|------|---------|
| **lightgbm** | >=3.3.0,<5.0.0 | LightGBM梯度提升树模型 | 模型训练模块 |
| **xgboost** | >=1.7.0,<3.0.0 | XGBoost梯度提升树模型 | 模型训练模块 |
| **scikit-learn** | >=1.2.0,<1.5.0 | 数据预处理、特征工程、评估指标 | 多个模块 |

**scikit-learn 具体用途**:
- `StandardScaler`, `MinMaxScaler`: 特征归一化
- `mean_absolute_error`, `mean_squared_error`, `r2_score`: 评估指标
- 未来可能用于特征选择、交叉验证等

### 配置和工具

| 包名 | 版本要求 | 用途 | 使用位置 |
|------|---------|------|---------|
| **pyyaml** | >=6.0,<7.0.0 | YAML配置文件解析 | 配置管理模块 |
| **loguru** | >=0.7.0,<0.8.0 | 优雅的日志记录 | 所有模块 |
| **tqdm** | >=4.65.0,<5.0.0 | 进度条显示 | 批量处理 |

**说明**:
- `pyyaml` 用于解析配置文件
- `loguru` 提供彩色日志、自动轮转等功能，比标准库logging更易用
- `tqdm` 在处理大批量文件时显示进度条，提升用户体验

### 数据可视化

| 包名 | 版本要求 | 用途 | 使用位置 |
|------|---------|------|---------|
| **matplotlib** | >=3.5.0,<4.0.0 | 基础绘图库 | Jupyter notebooks |
| **seaborn** | >=0.12.0,<1.0.0 | 统计可视化 | Jupyter notebooks |

**说明**:
- 主要用于数据探索和结果可视化
- 不影响核心数据处理和模型训练流程

### Jupyter Notebook支持

| 包名 | 版本要求 | 用途 | 使用位置 |
|------|---------|------|---------|
| **jupyter** | >=1.0.0,<2.0.0 | Jupyter生态系统 | 交互式开发 |
| **ipykernel** | >=6.20.0,<7.0.0 | Jupyter内核支持 | notebook运行环境 |
| **notebook** | >=6.5.0,<8.0.0 | Jupyter Notebook界面 | 交互式开发 |

**说明**:
- 用于运行交互式分析
- 如果不使用notebook，可以不安装这部分依赖

### 开发工具（可选）

| 包名 | 版本要求 | 用途 | 使用位置 |
|------|---------|------|---------|
| **pytest** | >=7.2.0,<9.0.0 | 单元测试框架 | `tests/` 目录 |
| **black** | >=23.0.0,<25.0.0 | 代码自动格式化 | 开发环境 |
| **flake8** | >=6.0.0,<8.0.0 | 代码风格检查 | 开发环境 |
| **isort** | >=5.12.0,<6.0.0 | 导入语句排序 | 开发环境 |

**说明**:
- 这些工具在 `requirements.txt` 中被注释掉，按需安装
- 用于提高代码质量和开发效率

## 📊 依赖关系图

```
数据处理流程:
Excel文件 → openpyxl → pandas/numpy → pyarrow → Parquet文件

特征工程:
pandas/numpy → scikit-learn (预处理) → 特征数据

模型训练:
特征数据 → lightgbm/xgboost → 训练好的模型 → 评估指标 (scikit-learn)

配置管理:
YAML文件 → pyyaml → Python字典 → 各个模块

日志和监控:
loguru (日志记录) + tqdm (进度显示) → 运行状态监控

可视化分析:
数据 → matplotlib/seaborn → 图表 (在Jupyter中)
```

## 💾 安装大小估算

| 类别 | 大小估算 | 说明 |
|------|---------|------|
| 核心依赖 | ~500 MB | pandas, numpy, pyarrow, openpyxl |
| 机器学习 | ~200 MB | lightgbm, xgboost, scikit-learn |
| 可视化 | ~100 MB | matplotlib, seaborn |
| Jupyter | ~50 MB | jupyter, notebook |
| **总计** | **~850 MB** | 不含Conda/pip本身 |

## 🚀 快速安装

> 提示：`environment.yml` 仅包含 Python + pandas/numpy/openpyxl/pyarrow/tqdm/loguru（基础），完整依赖请再执行一次 `pip install -r requirements.txt`。

### 方式1: 使用 pip（推荐）

```bash
# 安装所有依赖（包括Jupyter和可视化）
pip install -r requirements.txt

# 仅安装核心依赖（不含Jupyter和开发工具）
pip install pandas numpy openpyxl pyarrow lightgbm xgboost scikit-learn pyyaml loguru tqdm
```

### 方式2: conda + pip（推荐）

```bash
# 创建环境（基础依赖）
conda env create -f environment.yml
conda activate power_predict

# 安装完整依赖
pip install -r requirements.txt
```

## ⚙️ 版本选择说明

### 为什么使用这些版本范围？

1. **pandas <2.3.0**: 
   - pandas 2.0以上有一些破坏性更改
   - 保持在2.x系列但避免最新版本的潜在问题

2. **numpy <2.0.0**:
   - numpy 2.0是大版本更新，可能有兼容性问题
   - 保持在1.x系列确保稳定性

3. **lightgbm >=3.3.0**:
   - 3.3.0引入了重要性能改进
   - 支持Python 3.8-3.11

4. **xgboost >=1.7.0**:
   - 1.7.0支持Python 3.11
   - 性能和稳定性较好

5. **scikit-learn <1.5.0**:
   - 保持在稳定的1.x系列
   - 避免最新版本可能的API变化

## 🔧 依赖冲突解决

### 常见问题

**问题1**: `numpy` 版本冲突
```bash
# 解决方法：先安装numpy
pip install 'numpy>=1.23.0,<2.0.0'
pip install -r requirements.txt
```

**问题2**: `lightgbm` 或 `xgboost` 安装失败
```bash
# macOS用户
brew install libomp
pip install lightgbm xgboost

# Linux用户
sudo apt-get install libgomp1
pip install lightgbm xgboost

# Windows用户
# 使用conda安装更稳定
conda install lightgbm xgboost -c conda-forge
```

**问题3**: `pyarrow` 版本不兼容
```bash
# 清除缓存重新安装
pip cache purge
pip install --no-cache-dir 'pyarrow>=10.0.0,<15.0.0'
```

## 📋 依赖检查清单

安装完成后，运行以下脚本检查依赖：

```python
# check_dependencies.py
import sys

def check_import(package_name, import_name=None):
    """检查包是否可以导入"""
    if import_name is None:
        import_name = package_name
    
    try:
        module = __import__(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"✓ {package_name:20s} {version}")
        return True
    except ImportError:
        print(f"✗ {package_name:20s} NOT INSTALLED")
        return False

print("=" * 60)
print("检查项目依赖安装状态")
print("=" * 60)

packages = [
    ('pandas', 'pandas'),
    ('numpy', 'numpy'),
    ('openpyxl', 'openpyxl'),
    ('pyarrow', 'pyarrow'),
    ('lightgbm', 'lightgbm'),
    ('xgboost', 'xgboost'),
    ('scikit-learn', 'sklearn'),
    ('pyyaml', 'yaml'),
    ('loguru', 'loguru'),
    ('tqdm', 'tqdm'),
    ('matplotlib', 'matplotlib'),
    ('seaborn', 'seaborn'),
]

results = [check_import(pkg, imp) for pkg, imp in packages]

print("=" * 60)
if all(results):
    print("✓ 所有核心依赖已安装")
else:
    print("✗ 部分依赖缺失，请运行: pip install -r requirements.txt")
print("=" * 60)
```

运行检查：
```bash
python check_dependencies.py
```

## 🔄 更新依赖

定期更新依赖以获取bug修复和性能改进：

```bash
# 查看可更新的包
pip list --outdated

# 更新所有包（谨慎使用）
pip install --upgrade -r requirements.txt

# 更新特定包
pip install --upgrade pandas numpy
```

## 📚 相关资源

- [pandas文档](https://pandas.pydata.org/docs/)
- [LightGBM文档](https://lightgbm.readthedocs.io/)
- [XGBoost文档](https://xgboost.readthedocs.io/)
- [scikit-learn文档](https://scikit-learn.org/stable/)
- [loguru文档](https://loguru.readthedocs.io/)

---

**文档版本**: v1.0  
**更新日期**: 2026-01-19  
**Python版本要求**: >= 3.8, < 3.12
