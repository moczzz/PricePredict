"""
日志管理模块
"""
from loguru import logger
import sys
from pathlib import Path


def setup_logger(log_dir: str = "logs", 
                log_level: str = "INFO",
                log_file: str = "load_predict.log"):
    """
    设置日志配置
    
    Args:
        log_dir: 日志目录
        log_level: 日志级别
        log_file: 日志文件名
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # 移除默认handler
    logger.remove()
    
    # 添加控制台输出
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level
    )
    
    # 添加文件输出
    logger.add(
        log_path / log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=log_level,
        rotation="100 MB",
        retention="30 days",
        compression="zip"
    )
    
    return logger
