"""
电价模型训练公共逻辑：数据加载、时序划分、回归/分类训练与评估。
"""
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, f1_score


def load_price_prediction_table(
    project_root: Path,
    table_name: str,
    config: dict,
) -> pd.DataFrame:
    """加载指定预测表。table_name 为 config.data 中的键，如 prediction_table_d14。"""
    data_cfg = config.get("data", {})
    base = Path(data_cfg.get("features_dir", "processed/features_engineered/price"))
    fname = data_cfg.get(
        table_name,
        {
            "prediction_table_d14": "prediction_table_d14.parquet",
            "prediction_table_monthly": "prediction_table_monthly.parquet",
            "prediction_table_da_vs_rt": "prediction_table_da_vs_rt.parquet",
        }.get(table_name, table_name),
    )
    path = (project_root / base / fname) if not Path(fname).is_absolute() else Path(fname)
    if not path.exists():
        raise FileNotFoundError(f"预测表不存在: {path}")
    return pd.read_parquet(path)


def get_feature_and_target_columns(
    df: pd.DataFrame,
    target_cols: List[str],
) -> Tuple[List[str], List[str]]:
    """
    得到特征列：
    - 排除 date
    - 排除所有 y_*（避免把其它任务的目标列误当作特征，如 y_日前_D1~D4）
    - 排除 target_cols
    """
    exclude = {"date"} | set(target_cols)
    feature_cols = [
        c
        for c in df.columns
        if c not in exclude
        and not str(c).startswith("y_")
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return feature_cols, target_cols


def time_based_split(
    X: pd.DataFrame,
    y: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按时间顺序划分训练/验证/测试。"""
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val
    if n_test <= 0:
        n_test = 0
        n_val = n - n_train

    X_train, X_val = X.iloc[:n_train], X.iloc[n_train : n_train + n_val]
    X_test = X.iloc[n_train + n_val :]
    y_train = y.iloc[:n_train]
    y_val = y.iloc[n_train : n_train + n_val]
    y_test = y.iloc[n_train + n_val :]
    return X_train, X_val, X_test, y_train, y_val, y_test


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """MAPE/MAE/RMSE。"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.abs(y_true)
    denom[denom < 1e-6] = 1e-6
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """准确率、F1。"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) == 0:
        return {"accuracy": np.nan, "f1": np.nan}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
