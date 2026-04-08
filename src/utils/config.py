"""
配置管理模块
"""
import yaml
from pathlib import Path
from typing import Dict, Any
from loguru import logger


def load_config(config_path: Path) -> Dict[str, Any]:
    """
    加载YAML配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    if not config_path.exists():
        logger.warning(f"配置文件不存在: {config_path}，返回空配置")
        return {}
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config or {}
