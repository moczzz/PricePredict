# 环境配置指南

## 📋 前置要求

- **Python**: 3.8 - 3.11 （推荐 3.9 或 3.10）
- **Conda**: Anaconda 或 Miniconda
- **磁盘空间**: 至少 2GB 可用空间（用于依赖包）
- **内存**: 建议 8GB 以上（用于数据处理）

## 🚀 快速开始（推荐）

### 方法一：conda + pip（推荐，确保完整依赖）

环境名已在文件中固定为 `power_predict`。`environment.yml` 仅包含 Python 与核心基础库，完整依赖需再执行一次 pip 安装。

```bash
# 1. 使用 environment.yml 创建基础环境
conda env create -f environment.yml

# 2. 激活环境
conda activate power_predict

# 3. 安装完整依赖（与 requirements.txt 对齐）
pip install -r requirements.txt

# 4. 验证安装
python check_dependencies.py
```

### 方法二：仅使用 pip

如果您更习惯使用 pip：

```bash
# 1. 创建 conda 环境（仅 Python）
conda create -n power_predict python=3.9 -y

# 2. 激活环境
conda activate power_predict

# 3. 使用 pip 安装所有依赖
pip install -r requirements.txt

# 4. 验证安装
python check_dependencies.py
```

### 方法三：手动逐步安装

如果您更喜欢完全手动控制：

```bash
# 1. 创建环境
conda create -n power_predict python=3.9 -y
conda activate power_predict

# 2. 安装核心数据处理库
conda install pandas numpy openpyxl -y

# 3. 安装高效存储格式支持
conda install pyarrow -c conda-forge -y

# 4. 安装机器学习库
conda install lightgbm xgboost scikit-learn -c conda-forge -y

# 5. 安装配置和工具
conda install pyyaml tqdm -c conda-forge -y
pip install loguru

# 6. 安装可视化（可选）
conda install matplotlib seaborn -y

# 7. 安装Jupyter（可选）
conda install jupyter notebook ipykernel -y

# 8. 验证安装
python check_dependencies.py
```

## ✅ 验证安装

### 自动检查（推荐）

使用提供的检查脚本：

```bash
python check_dependencies.py
```

输出示例：
```
======================================================================
🔍 负荷与电价预测项目 - 依赖检查
======================================================================

【核心数据处理库】
✓ pandas               v2.0.3
✓ numpy                v1.24.3
✓ openpyxl             v3.1.2
✓ pyarrow              v12.0.1

【机器学习和建模】
✓ lightgbm             v3.3.5
✓ xgboost              v1.7.6
✓ scikit-learn         v1.3.0

【配置和工具】
✓ pyyaml               v6.0
✓ loguru               v0.7.0
✓ tqdm                 v4.65.0

======================================================================
✅ 所有核心依赖已正确安装！

🚀 可以开始运行项目:
   python scripts/01_process_data.py
======================================================================
```

### 手动检查

也可以手动验证关键包：

```bash
# 检查核心库
python -c "import pandas; import numpy; print('核心库: OK')"

# 检查Excel读取
python -c "import openpyxl; import pyarrow; print('文件支持: OK')"

# 检查机器学习库
python -c "import lightgbm; import xgboost; import sklearn; print('ML库: OK')"

# 检查配置工具
python -c "import yaml; import loguru; print('工具库: OK')"
```

## 环境管理命令

```bash
# 查看所有 conda 环境
conda env list

# 激活环境
conda activate power_predict

# 退出环境
conda deactivate

# 删除环境（如需重新配置）
conda env remove -n power_predict

# 更新环境（如果修改了 environment.yml）
conda env update -f environment.yml --prune
```

## 📦 依赖包说明

### 核心依赖（必需）

| 包名 | 版本要求 | 用途 | 安装大小 |
|------|----------|------|---------|
| **pandas** | >=1.5.0,<2.3.0 | 数据处理核心库 | ~150 MB |
| **numpy** | >=1.23.0,<2.0.0 | 数值计算和数组操作 | ~50 MB |
| **openpyxl** | >=3.1.0,<3.2.0 | 读取Excel文件(.xlsx) | ~10 MB |
| **pyarrow** | >=10.0.0,<15.0.0 | Parquet格式支持 | ~100 MB |
| **lightgbm** | >=3.3.0,<5.0.0 | LightGBM模型 | ~50 MB |
| **xgboost** | >=1.7.0,<3.0.0 | XGBoost模型 | ~50 MB |
| **scikit-learn** | >=1.2.0,<1.5.0 | 预处理和评估指标 | ~80 MB |
| **pyyaml** | >=6.0,<7.0.0 | YAML配置文件解析 | ~5 MB |
| **loguru** | >=0.7.0,<0.8.0 | 日志记录 | ~5 MB |
| **tqdm** | >=4.65.0,<5.0.0 | 进度条显示 | ~5 MB |

**总计**: ~500 MB

### 可选依赖

| 包名 | 版本要求 | 用途 | 安装大小 |
|------|----------|------|---------|
| **matplotlib** | >=3.5.0,<4.0.0 | 基础绘图 | ~50 MB |
| **seaborn** | >=0.12.0,<1.0.0 | 统计可视化 | ~10 MB |
| **jupyter** | >=1.0.0,<2.0.0 | Jupyter生态 | ~20 MB |
| **notebook** | >=6.5.0,<8.0.0 | Notebook界面 | ~20 MB |

**总计**: ~100 MB

> 💡 详细的依赖说明请查看 [DEPENDENCIES.md](DEPENDENCIES.md)

## 🔧 故障排除

### 问题1：conda 命令找不到

**现象**: `bash: conda: command not found`

**解决方案**:
```bash
# 检查conda是否安装
which conda

# 如果未安装，下载并安装Miniconda
# Windows: 从 https://docs.conda.io/en/latest/miniconda.html 下载安装包
# macOS/Linux:
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

### 问题2：lightgbm 或 xgboost 安装失败

**现象**: 编译错误或缺少依赖

**解决方案**:
```bash
# macOS用户
brew install libomp cmake
pip install lightgbm xgboost

# Linux用户
sudo apt-get install -y libgomp1 cmake
pip install lightgbm xgboost

# Windows用户（推荐使用conda）
conda install lightgbm xgboost -c conda-forge
```

### 问题3：numpy 版本冲突

**现象**: `numpy` 版本不兼容

**解决方案**:
```bash
# 先卸载再重装
pip uninstall numpy -y
pip install 'numpy>=1.23.0,<2.0.0'

# 或使用conda
conda install 'numpy>=1.23.0,<2.0.0'
```

### 问题4：pyarrow 安装失败

**现象**: `pyarrow` 版本不兼容或安装错误

**解决方案**:
```bash
# 清除pip缓存重新安装
pip cache purge
pip install --no-cache-dir 'pyarrow>=10.0.0,<15.0.0'

# 或使用conda
conda install pyarrow -c conda-forge
```

### 问题5：环境冲突或损坏

**解决方案**:
```bash
# 完全删除并重建环境
conda env remove -n power_predict
conda env create -f environment.yml
conda activate power_predict
python check_dependencies.py
```

### 问题6：磁盘空间不足

**检查空间**:
```bash
# Windows PowerShell
Get-PSDrive C | Select-Object Used,Free

# Linux/macOS
df -h

# 清理conda缓存
conda clean --all -y

# 清理pip缓存
pip cache purge
```

### 问题7：依赖检查失败

**解决方案**:
```bash
# 查看详细错误
python check_dependencies.py

# 根据提示单独安装缺失的包
pip install <缺失的包>

# 或者重新安装所有依赖
pip install -r requirements.txt --force-reinstall
```

## 💡 常见提示

### 加速安装

使用国内镜像源可以显著加快安装速度：

```bash
# pip使用清华镜像
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# conda使用清华镜像
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
conda config --set show_channel_urls yes
```

### 最小化安装

如果只需要运行数据处理，不需要模型训练：

```bash
# 仅安装数据处理依赖
pip install pandas numpy openpyxl pyarrow pyyaml loguru tqdm
```

如果只需要模型训练，不需要可视化：

```bash
# 不安装matplotlib、seaborn、jupyter
pip install pandas numpy openpyxl pyarrow lightgbm xgboost scikit-learn pyyaml loguru tqdm
```

## 📞 获取帮助

如果遇到本文档未涵盖的问题：

1. 查看详细依赖说明: [DEPENDENCIES.md](DEPENDENCIES.md)
2. 运行依赖检查脚本: `python check_dependencies.py`
3. 查看项目架构文档: [PROJECT_STRUCTURE.md](../技术文档/PROJECT_STRUCTURE.md)
