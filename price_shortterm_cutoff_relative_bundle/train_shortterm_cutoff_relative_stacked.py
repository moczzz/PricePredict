#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd

# 交付包内：脚本位于 price_shortterm_cutoff_relative_bundle/，项目根目录为其父目录
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from src.features.price_external_hourly import merge_external_hourly_features
from src.data.price_data_loader import PriceDataLoader


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Cutoff-relative short-term hourly XGB with non-leak stacking.\n"
            "Stage-1 predicts 96h; Stage-2 uses Stage-1 predictions (OOF for train) as extra features.\n"
            "Split by reference_date 6:2:2; report metrics on full test set."
        )
    )
    p.add_argument("--data", default="processed/price_data/price_cleaned.parquet")
    p.add_argument("--market_price_excel", default="", help="可选：直接使用市场电价Excel（多sheet）训练")
    p.add_argument("--external_load_excel", default="2023-2025全市场负荷数据20260115.xlsx")
    p.add_argument("--external_quote_excel", default="报价分布模板（新）.xlsx")
    p.add_argument("--time_col", default="")
    p.add_argument("--target_col", default="")
    p.add_argument("--latency_days", type=float, default=6.0)
    p.add_argument("--cutoff_hour", type=int, default=12)
    p.add_argument("--reference_start", default="")
    p.add_argument("--reference_end", default="")
    p.add_argument("--reference_stride_days", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--oof_folds", type=int, default=3, help="时间序OOF折数（用于Stage-2训练特征生成）")
    p.add_argument("--max_refs", type=int, default=0, help="最多使用多少个reference_date（0=不限制）")
    p.add_argument("--xgb_n_estimators", type=int, default=2000, help="Stage-1 XGB树数上限")
    p.add_argument("--xgb_early_stopping_rounds", type=int, default=120, help="Stage-1 XGB早停轮数")
    p.add_argument(
        "--out_model_root",
        default="price_shortterm_cutoff_relative_bundle/models",
        help="模型输出根目录（其下会生成 versions/<ts>/ 与 current/）",
    )
    p.add_argument(
        "--out_metrics_dir",
        default="price_shortterm_cutoff_relative_bundle/metrics",
        help="训练指标 CSV 输出目录",
    )
    p.add_argument(
        "--log_file",
        default="",
        help="日志输出文件路径（默认 outputs/logs/shortterm_train_<timestamp>.log）",
    )
    return p.parse_args()


def _mk_logger(log_file: Path):
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    return _log


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _load_base_price_df_from_excel(project_root: Path, market_price_excel: str) -> pd.DataFrame:
    loader = PriceDataLoader({"data_path": str(project_root / "data")})
    p = Path(market_price_excel)
    if not p.is_absolute():
        p = project_root / p
    mkt = loader.load_market_price_data(file_path=p)
    if "datetime" not in mkt.columns or "日前电价" not in mkt.columns:
        raise RuntimeError(f"市场电价Excel解析失败，缺少关键列: {p}")
    return mkt[["datetime", "日前电价"]].rename(columns={"日前电价": "y"}).copy()


def _pick_col(df: pd.DataFrame, preferred: str, candidates: List[str]) -> str:
    if preferred and preferred in df.columns:
        return preferred
    for c in candidates:
        if c in df.columns:
            return c
    if len(df.columns) >= 2:
        return df.columns[1]
    raise ValueError(f"找不到列：preferred={preferred} candidates={candidates} 实际列={list(df.columns)}")


def _calendar_features(dt: pd.DatetimeIndex) -> pd.DataFrame:
    import holidays

    df = pd.DataFrame({"datetime": pd.to_datetime(dt)})
    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["day"] = df["datetime"].dt.day
    df["weekday"] = df["datetime"].dt.dayofweek
    df["hour"] = df["datetime"].dt.hour
    df["day_of_year"] = df["datetime"].dt.dayofyear
    df["week_of_year"] = df["datetime"].dt.isocalendar().week.astype(int)
    df["season"] = df["month"] % 12 // 3 + 1

    years = range(int(df["year"].min()), int(df["year"].max()) + 2)
    china_holidays = holidays.China(years=years)
    df["is_holiday"] = df["datetime"].dt.date.isin(china_holidays).astype(int)
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["is_workday"] = ((df["weekday"] < 5) & (df["is_holiday"] == 0)).astype(int)
    return df


def _sin_cos(x: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    ang = 2.0 * np.pi * (x.astype(float) / float(period))
    return np.sin(ang), np.cos(ang)


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if y_true.size == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan")}
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = np.clip(np.abs(y_true), 1e-6, None)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def _valid_reference_dates(
    dt_min: pd.Timestamp,
    dt_max: pd.Timestamp,
    latency_days: float,
    cutoff_hour: int,
    reference_start: Optional[pd.Timestamp],
    reference_end: Optional[pd.Timestamp],
    stride_days: int,
) -> List[pd.Timestamp]:
    s = reference_start.normalize() if reference_start is not None else dt_min.normalize()
    e = reference_end.normalize() if reference_end is not None else dt_max.normalize()
    if e < s:
        return []
    refs: List[pd.Timestamp] = []
    for ref in pd.date_range(s, e, freq=f"{max(int(stride_days),1)}D"):
        ref = pd.to_datetime(ref).normalize()
        cutoff = (ref - pd.Timedelta(days=float(latency_days))) + pd.Timedelta(hours=int(cutoff_hour))
        if cutoff - pd.Timedelta(hours=720 - 1) < dt_min:
            continue
        horizon_start = ref + pd.Timedelta(days=1)
        horizon_end = horizon_start + pd.Timedelta(hours=96)
        if horizon_end > dt_max:
            continue
        refs.append(ref)
    return refs


def _build_cutoff_relative_dataset(
    df: pd.DataFrame,
    refs: List[pd.Timestamp],
    latency_days: float,
    cutoff_hour: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    每个 reference_date 产出 96 行，历史特征固定于 cutoff（<=cutoff 的真实数据），
    未来每小时只变化日历特征 + horizon。
    """
    from src.utils.data_latency import compute_d_minus_cutoff

    y_series = df.set_index("datetime")["y"].sort_index()
    exog_cols = [c for c in df.columns if c not in ("datetime", "y")]
    exog_series = {c: pd.to_numeric(df.set_index("datetime")[c], errors="coerce").sort_index() for c in exog_cols}

    roll_mean_1d = y_series.rolling(window=24, min_periods=24).mean()
    roll_std_1d = y_series.rolling(window=24, min_periods=24).std()
    roll_mean_3d = y_series.rolling(window=72, min_periods=72).mean()
    roll_mean_7d = y_series.rolling(window=168, min_periods=168).mean()
    roll_std_7d = y_series.rolling(window=168, min_periods=168).std()
    roll_mean_30d = y_series.rolling(window=720, min_periods=720).mean()

    # cutoff 状态统计：分位数/极值/幅度（全部严格截止到 cutoff）
    r24 = y_series.rolling(window=24, min_periods=24)
    r72 = y_series.rolling(window=72, min_periods=72)
    r168 = y_series.rolling(window=168, min_periods=168)
    q24_p10 = r24.quantile(0.10)
    q24_p50 = r24.quantile(0.50)
    q24_p90 = r24.quantile(0.90)
    max24 = r24.max()
    min24 = r24.min()
    q72_p10 = r72.quantile(0.10)
    q72_p50 = r72.quantile(0.50)
    q72_p90 = r72.quantile(0.90)
    max72 = r72.max()
    min72 = r72.min()
    q168_p10 = r168.quantile(0.10)
    q168_p50 = r168.quantile(0.50)
    q168_p90 = r168.quantile(0.90)
    max168 = r168.max()
    min168 = r168.min()

    lag_hours = [0, 24, 48, 72, 168, 336, 672]

    rows: List[pd.DataFrame] = []
    ys: List[np.ndarray] = []
    for ref in refs:
        cutoff = compute_d_minus_cutoff(ref, latency_days=float(latency_days), cutoff_hour=int(cutoff_hour), tz=None)
        cutoff = pd.to_datetime(cutoff)
        if cutoff not in y_series.index:
            continue

        lag_vals = {}
        ok = True
        for h in lag_hours:
            ts = cutoff - pd.Timedelta(hours=int(h))
            if ts not in y_series.index:
                ok = False
                break
            lag_vals[f"lag_from_cutoff_{h}h"] = float(y_series.loc[ts])
        if not ok:
            continue

        roll_vals = {
            "roll_mean_1d_to_cutoff": float(roll_mean_1d.loc[cutoff]),
            "roll_std_1d_to_cutoff": float(roll_std_1d.loc[cutoff]),
            "roll_mean_3d_to_cutoff": float(roll_mean_3d.loc[cutoff]),
            "roll_mean_7d_to_cutoff": float(roll_mean_7d.loc[cutoff]),
            "roll_std_7d_to_cutoff": float(roll_std_7d.loc[cutoff]),
            "roll_mean_30d_to_cutoff": float(roll_mean_30d.loc[cutoff]),
        }
        extra_vals = {
            "p10_24h_to_cutoff": float(q24_p10.loc[cutoff]),
            "p50_24h_to_cutoff": float(q24_p50.loc[cutoff]),
            "p90_24h_to_cutoff": float(q24_p90.loc[cutoff]),
            "amp_24h_to_cutoff": float(max24.loc[cutoff] - min24.loc[cutoff]),
            "p10_72h_to_cutoff": float(q72_p10.loc[cutoff]),
            "p50_72h_to_cutoff": float(q72_p50.loc[cutoff]),
            "p90_72h_to_cutoff": float(q72_p90.loc[cutoff]),
            "amp_72h_to_cutoff": float(max72.loc[cutoff] - min72.loc[cutoff]),
            "p10_168h_to_cutoff": float(q168_p10.loc[cutoff]),
            "p50_168h_to_cutoff": float(q168_p50.loc[cutoff]),
            "p90_168h_to_cutoff": float(q168_p90.loc[cutoff]),
            "amp_168h_to_cutoff": float(max168.loc[cutoff] - min168.loc[cutoff]),
        }
        # cutoff 变化量（由 lag_from_cutoff_*h 计算得到）
        extra_vals["delta_24h_at_cutoff"] = lag_vals["lag_from_cutoff_0h"] - lag_vals["lag_from_cutoff_24h"]
        extra_vals["delta_48h_at_cutoff"] = lag_vals["lag_from_cutoff_0h"] - lag_vals["lag_from_cutoff_48h"]
        extra_vals["delta_168h_at_cutoff"] = lag_vals["lag_from_cutoff_0h"] - lag_vals["lag_from_cutoff_168h"]

        if not np.isfinite(list(roll_vals.values())).all() or not np.isfinite(list(extra_vals.values())).all():
            continue

        horizon_start = ref + pd.Timedelta(days=1)
        fut_dt = pd.date_range(horizon_start, horizon_start + pd.Timedelta(hours=95), freq="H")
        cal = _calendar_features(pd.DatetimeIndex(fut_dt))
        cal["reference_date"] = ref
        cal["cutoff"] = cutoff
        cal["horizon_h"] = np.arange(1, 97, dtype=int)
        cal["horizon_day"] = ((cal["horizon_h"] - 1) // 24 + 1).astype(int)
        # horizon 周期特征：帮助 D+1/D+2 的日内形态
        cal["horizon_hour"] = ((cal["horizon_h"] - 1) % 24).astype(int)
        hh_sin, hh_cos = _sin_cos(cal["horizon_hour"].to_numpy(), 24.0)
        cal["horizon_hour_sin"] = hh_sin
        cal["horizon_hour_cos"] = hh_cos
        hd_sin, hd_cos = _sin_cos(cal["horizon_day"].to_numpy(), 4.0)
        cal["horizon_day_sin"] = hd_sin
        cal["horizon_day_cos"] = hd_cos

        for k, v in {**lag_vals, **roll_vals, **extra_vals}.items():
            cal[k] = v

        # 外部特征：严格使用 cutoff 及其历史窗口统计（避免未来泄露）
        for c, ser in exog_series.items():
            if cutoff not in ser.index:
                continue
            c_safe = str(c)
            s24 = ser.rolling(window=24, min_periods=1)
            s168 = ser.rolling(window=168, min_periods=1)
            v0 = float(ser.loc[cutoff]) if pd.notna(ser.loc[cutoff]) else 0.0
            v24 = float(ser.loc[cutoff - pd.Timedelta(hours=24)]) if (cutoff - pd.Timedelta(hours=24)) in ser.index and pd.notna(ser.loc[cutoff - pd.Timedelta(hours=24)]) else v0
            v168 = float(ser.loc[cutoff - pd.Timedelta(hours=168)]) if (cutoff - pd.Timedelta(hours=168)) in ser.index and pd.notna(ser.loc[cutoff - pd.Timedelta(hours=168)]) else v0
            cal[f"exog__{c_safe}__lag0"] = v0
            cal[f"exog__{c_safe}__lag24"] = v24
            cal[f"exog__{c_safe}__lag168"] = v168
            m24 = s24.mean().loc[cutoff] if cutoff in s24.mean().index else np.nan
            m168 = s168.mean().loc[cutoff] if cutoff in s168.mean().index else np.nan
            std24 = s24.std().loc[cutoff] if cutoff in s24.std().index else np.nan
            cal[f"exog__{c_safe}__roll24_mean"] = float(m24) if pd.notna(m24) else v0
            cal[f"exog__{c_safe}__roll168_mean"] = float(m168) if pd.notna(m168) else v0
            cal[f"exog__{c_safe}__roll24_std"] = float(std24) if pd.notna(std24) else 0.0

        y_true = y_series.reindex(fut_dt).to_numpy(dtype=float)
        if np.any(~np.isfinite(y_true)):
            continue
        rows.append(cal)
        ys.append(y_true.reshape(-1))

    if not rows:
        return pd.DataFrame(), np.array([])
    Xdf = pd.concat(rows, ignore_index=True)
    y = np.concatenate(ys, axis=0)
    return Xdf, y


def _stage2_features_from_stage1_pred(df_X: pd.DataFrame, stage1_pred: np.ndarray) -> pd.DataFrame:
    """
    df_X 对应 96h*refs 的行（必须含 reference_date, horizon_h），stage1_pred 为同顺序预测值。
    构造“已预测值”相关特征：pred_k, pred_lag1, pred_lag24, pred_rollmean24, pred_rollstd24。
    注意：这些只依赖 stage1_pred（若用于训练，stage1_pred 必须 OOF 才不泄露）。
    """
    out = pd.DataFrame(index=df_X.index)
    out["stage1_pred"] = stage1_pred.astype(float)

    tmp = df_X[["reference_date", "horizon_h"]].copy()
    tmp["stage1_pred"] = out["stage1_pred"].values
    tmp = tmp.sort_values(["reference_date", "horizon_h"]).reset_index(drop=False).rename(columns={"index": "_idx"})

    # lag1/lag24 within each reference_date sequence
    tmp["stage1_pred_lag1"] = tmp.groupby("reference_date")["stage1_pred"].shift(1)
    tmp["stage1_pred_lag24"] = tmp.groupby("reference_date")["stage1_pred"].shift(24)

    # rolling over previous 24 preds (exclude current): use shift(1) then rolling(24)
    g = tmp.groupby("reference_date")["stage1_pred"]
    tmp["_s1_shift1"] = g.shift(1)
    tmp["stage1_pred_rollmean24"] = tmp.groupby("reference_date")["_s1_shift1"].rolling(window=24, min_periods=1).mean().reset_index(level=0, drop=True)
    tmp["stage1_pred_rollstd24"] = tmp.groupby("reference_date")["_s1_shift1"].rolling(window=24, min_periods=2).std().reset_index(level=0, drop=True)

    tmp = tmp.set_index("_idx")
    out["stage1_pred_lag1"] = tmp["stage1_pred_lag1"]
    out["stage1_pred_lag24"] = tmp["stage1_pred_lag24"]
    out["stage1_pred_rollmean24"] = tmp["stage1_pred_rollmean24"]
    out["stage1_pred_rollstd24"] = tmp["stage1_pred_rollstd24"]

    return out.fillna(0.0)


def _fit_xgb_regressor(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    seed: int,
    n_estimators: int,
    early_stopping_rounds: int,
):
    import xgboost as xgb

    model = xgb.XGBRegressor(
        n_estimators=int(n_estimators),
        learning_rate=0.03,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=int(seed),
        n_jobs=0,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        verbose=False,
        early_stopping_rounds=int(early_stopping_rounds),
    )
    return model


def _safe_log1p(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    # 日前电价应为正；若出现极小/负值，做下限裁剪以避免 NaN
    y = np.clip(y, -0.999, None)
    return np.log1p(y)


def _safe_expm1(y_log: np.ndarray) -> np.ndarray:
    return np.expm1(np.asarray(y_log, dtype=float))


def _fit_bias_table(
    X_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon_days: Tuple[int, ...],
    keys: Tuple[str, ...],
    clip_abs: float = 200.0,
    smooth_lambda: float = 0.0,
) -> pd.DataFrame:
    """
    训练一个非常保守的偏置表：按 keys 分组，取残差均值。
    - 只在指定 horizon_days 上拟合（例如 (1,2)）
    - 残差做裁剪，避免极端值主导
    """
    d = X_df[list(keys) + ["horizon_day"]].copy()
    d["y_true"] = np.asarray(y_true, dtype=float)
    d["y_pred"] = np.asarray(y_pred, dtype=float)
    d = d[d["horizon_day"].isin(list(horizon_days))].copy()
    d["resid"] = d["y_true"] - d["y_pred"]
    d["resid"] = d["resid"].clip(-float(clip_abs), float(clip_abs))
    grp = d.groupby(list(keys), dropna=False)["resid"]
    agg = grp.agg(["sum", "count"]).reset_index()
    global_mean = float(d["resid"].mean()) if len(d) else 0.0
    lam = float(max(smooth_lambda, 0.0))
    # 平滑：bias = (sum + lam * global_mean) / (count + lam)
    agg["bias"] = (agg["sum"] + lam * global_mean) / (agg["count"] + lam)
    g = agg[list(keys) + ["bias", "count"]].copy()
    return g


def _apply_bias_table(
    X_df: pd.DataFrame,
    y_pred: np.ndarray,
    bias_table: pd.DataFrame,
    horizon_days: Tuple[int, ...],
    keys: Tuple[str, ...],
) -> np.ndarray:
    d = X_df[list(keys) + ["horizon_day"]].copy()
    d["_idx"] = np.arange(len(d), dtype=int)
    merged = d.merge(bias_table, on=list(keys), how="left")
    bias = merged["bias"].fillna(0.0).to_numpy(dtype=float)
    mask = d["horizon_day"].isin(list(horizon_days)).to_numpy()
    out = np.asarray(y_pred, dtype=float).copy()
    out[mask] = out[mask] + bias[mask]
    return out


def _evaluate_pred_by_day(X_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> List[dict]:
    out = []
    out.append({"model": model_name, "scope": "overall", **_reg_metrics(y_true, y_pred)})
    h = X_df["horizon_day"].to_numpy()
    for d in [1, 2, 3, 4]:
        mask = (h == d)
        out.append({"model": model_name, "scope": f"D+{d}", **_reg_metrics(y_true[mask], y_pred[mask])})
    return out


def _time_oof_stage1_pred(
    df: pd.DataFrame,
    refs_train: List[pd.Timestamp],
    refs_val: List[pd.Timestamp],
    latency_days: float,
    cutoff_hour: int,
    folds: int,
    seed: int,
    base_feature_cols: List[str],
    xgb_n_estimators: int,
    xgb_early_stopping_rounds: int,
    log,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    返回：
    - X_train_df：训练集样本（含 reference_date/horizon 信息）
    - y_train：训练集标签
    - stage1_oof_pred_train：训练集 OOF 预测（用于训练 stage2，避免泄露）
    """
    # 构造训练集
    X_train_df, y_train = _build_cutoff_relative_dataset(df, refs_train, latency_days, cutoff_hour)
    if X_train_df.empty:
        raise RuntimeError("训练集构造失败")

    # 将 refs_train 按时间分成 folds 个块，做 expanding OOF
    refs_sorted = list(refs_train)
    n = len(refs_sorted)
    folds = int(np.clip(folds, 2, 10))
    fold_sizes = [n // folds] * folds
    for i in range(n % folds):
        fold_sizes[i] += 1
    boundaries = np.cumsum([0] + fold_sizes)

    # 为每个 reference_date 的 96 行收集 OOF 预测
    oof = np.full(len(X_train_df), np.nan, dtype=float)

    # 便于按 ref 子集取出行
    ref_col = X_train_df["reference_date"]
    for fi in range(folds):
        start = int(boundaries[fi])
        end = int(boundaries[fi + 1])
        fold_refs = refs_sorted[start:end]
        if not fold_refs:
            continue
        train_refs = refs_sorted[:start]  # expanding
        if len(train_refs) < max(5, int(0.05 * n)):
            # 前几折训练太短，跳过（这些折的 OOF 之后用“后训练”补齐）
            continue
        log(f"OOF fold {fi+1}/{folds}: train_refs={len(train_refs)}, val_refs={len(fold_refs)}")

        X_tr_df, y_tr = _build_cutoff_relative_dataset(df, train_refs, latency_days, cutoff_hour)
        X_va_df, y_va = _build_cutoff_relative_dataset(df, fold_refs, latency_days, cutoff_hour)
        if X_tr_df.empty or X_va_df.empty:
            continue

        model = _fit_xgb_regressor(
            X_tr_df[base_feature_cols].fillna(0),
            _safe_log1p(y_tr),
            X_va_df[base_feature_cols].fillna(0),
            _safe_log1p(y_va),
            seed=seed + fi,
            n_estimators=xgb_n_estimators,
            early_stopping_rounds=xgb_early_stopping_rounds,
        )
        pred_va = model.predict(X_va_df[base_feature_cols].fillna(0))

        idx = X_train_df.index[ref_col.isin(fold_refs)].to_numpy()
        # X_va_df 的行顺序与 X_train_df 在该 ref 子集下应一致（都按 ref, datetime 构造）
        if len(idx) == len(pred_va):
            oof[idx] = pred_va

    # 对仍为 NaN 的部分，用“用全部 refs_train 训练的 stage1”补齐（不会用于自身折的验证，所以泄露风险小于 NaN）
    if np.any(~np.isfinite(oof)):
        X_full_df, y_full = _build_cutoff_relative_dataset(df, refs_train, latency_days, cutoff_hour)
        # 用 refs_val 做 eval_set 仅用于拟合稳定，不用它生成训练 OOF
        X_val_df, y_val = _build_cutoff_relative_dataset(df, refs_val, latency_days, cutoff_hour) if refs_val else (pd.DataFrame(), np.array([]))
        if not X_val_df.empty:
            model_full = _fit_xgb_regressor(
                X_full_df[base_feature_cols].fillna(0),
                _safe_log1p(y_full),
                X_val_df[base_feature_cols].fillna(0),
                _safe_log1p(y_val),
                seed=seed,
                n_estimators=xgb_n_estimators,
                early_stopping_rounds=xgb_early_stopping_rounds,
            )
        else:
            # 退化：用训练集自身做 eval
            cut = int(len(X_full_df) * 0.8)
            model_full = _fit_xgb_regressor(
                X_full_df[base_feature_cols].fillna(0).iloc[:cut],
                _safe_log1p(y_full[:cut]),
                X_full_df[base_feature_cols].fillna(0).iloc[cut:],
                _safe_log1p(y_full[cut:]),
                seed=seed,
                n_estimators=xgb_n_estimators,
                early_stopping_rounds=xgb_early_stopping_rounds,
            )
        pred_full = model_full.predict(X_train_df[base_feature_cols].fillna(0))
        oof = np.where(np.isfinite(oof), oof, pred_full)

    return X_train_df, y_train, oof.astype(float)


def main() -> None:
    args = _parse_args()
    np.random.seed(int(args.seed))
    stamp0 = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    if args.log_file.strip():
        log_path = Path(args.log_file.strip())
        if not log_path.is_absolute():
            log_path = project_root / log_path
    else:
        log_path = project_root / "outputs" / "logs" / f"shortterm_train_{stamp0}.log"
    log = _mk_logger(log_path)
    log("短周期训练启动")
    log(f"log_file={log_path}")

    if args.market_price_excel.strip():
        log(f"使用市场电价Excel作为训练主数据: {args.market_price_excel.strip()}")
        df = _load_base_price_df_from_excel(project_root, args.market_price_excel.strip())
    else:
        data_path = Path(args.data)
        if not data_path.is_absolute():
            data_path = project_root / data_path
        df0 = _read_table(data_path)
        time_col = _pick_col(df0, args.time_col, ["datetime", "时间", "date_time"])
        target_col = _pick_col(df0, args.target_col, ["日前电价", "��ǰ���", "day_ahead_price", "price_da_true"])
        df = df0[[time_col, target_col]].rename(columns={time_col: "datetime", target_col: "y"}).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.floor("H")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["datetime", "y"]).drop_duplicates(subset=["datetime"]).sort_values("datetime")
    df = merge_external_hourly_features(
        df,
        project_root,
        time_col="datetime",
        load_file=args.external_load_excel,
        quote_file=args.external_quote_excel,
    )

    dt_min = pd.to_datetime(df["datetime"].min())
    dt_max = pd.to_datetime(df["datetime"].max())
    ref_start = pd.to_datetime(args.reference_start) if args.reference_start else None
    ref_end = pd.to_datetime(args.reference_end) if args.reference_end else None

    refs = _valid_reference_dates(
        dt_min=dt_min,
        dt_max=dt_max,
        latency_days=float(args.latency_days),
        cutoff_hour=int(args.cutoff_hour),
        reference_start=ref_start,
        reference_end=ref_end,
        stride_days=int(args.reference_stride_days),
    )
    if len(refs) < 50:
        raise RuntimeError(f"可用 reference_date 太少：{len(refs)}（需要更长时间范围）")
    if int(args.max_refs) > 0 and len(refs) > int(args.max_refs):
        refs = refs[-int(args.max_refs):]
        log(f"应用 max_refs={args.max_refs}，使用最近 {len(refs)} 个 reference_date")

    # 6:2:2 split by reference_date
    n = len(refs)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    refs_train = refs[:n_train]
    refs_val = refs[n_train : n_train + n_val]
    refs_test = refs[n_train + n_val :]
    log(f"reference split: total={len(refs)} train={len(refs_train)} val={len(refs_val)} test={len(refs_test)}")

    # 先构造一次训练集以确定 Stage-1 特征列
    X_train_tmp, y_train_tmp = _build_cutoff_relative_dataset(df, refs_train, float(args.latency_days), int(args.cutoff_hour))
    if X_train_tmp.empty:
        raise RuntimeError("训练集构造失败")
    drop_cols = {"datetime", "reference_date", "cutoff"}
    base_feature_cols = [c for c in X_train_tmp.columns if c not in drop_cols]

    # 训练集 OOF Stage-1 预测（用于 Stage-2 训练，避免泄露）
    X_train_df, y_train, stage1_oof_pred_train = _time_oof_stage1_pred(
        df=df,
        refs_train=refs_train,
        refs_val=refs_val,
        latency_days=float(args.latency_days),
        cutoff_hour=int(args.cutoff_hour),
        folds=int(args.oof_folds),
        seed=int(args.seed),
        base_feature_cols=base_feature_cols,
        xgb_n_estimators=int(args.xgb_n_estimators),
        xgb_early_stopping_rounds=int(args.xgb_early_stopping_rounds),
        log=log,
    )

    # Stage-1 model trained on train+val for final test inference (no leakage into test)
    X_val_df, y_val = _build_cutoff_relative_dataset(df, refs_val, float(args.latency_days), int(args.cutoff_hour))
    X_test_df, y_test = _build_cutoff_relative_dataset(df, refs_test, float(args.latency_days), int(args.cutoff_hour))
    if X_val_df.empty or X_test_df.empty:
        raise RuntimeError("val/test 构造失败")

    stage1_final = _fit_xgb_regressor(
        pd.concat([X_train_df, X_val_df], ignore_index=True)[base_feature_cols].fillna(0),
        _safe_log1p(np.concatenate([y_train, y_val], axis=0)),
        X_val_df[base_feature_cols].fillna(0),
        _safe_log1p(y_val),
        seed=int(args.seed),
        n_estimators=int(args.xgb_n_estimators),
        early_stopping_rounds=int(args.xgb_early_stopping_rounds),
    )
    log("stage1 final fit done")
    stage1_pred_test = _safe_expm1(stage1_final.predict(X_test_df[base_feature_cols].fillna(0)))

    # Baseline metrics (stage-1 only) on test
    baseline_overall = _reg_metrics(y_test, stage1_pred_test)
    base_out = X_test_df[["horizon_day"]].copy()
    base_out["y_true"] = y_test
    base_out["y_pred"] = stage1_pred_test
    baseline_rows = [{"model": "stage1_baseline", "scope": "overall", **baseline_overall}]
    for d in [1, 2, 3, 4]:
        sub = base_out[base_out["horizon_day"] == d]
        baseline_rows.append({"model": "stage1_baseline", "scope": f"D+{d}", **_reg_metrics(sub["y_true"].values, sub["y_pred"].values)})

    # Stage-2 training data: base features + stage1_oof_pred-derived features
    # OOF pred also needs to be on original scale
    stage1_oof_pred_train = _safe_expm1(stage1_oof_pred_train)
    s2_extra_train = _stage2_features_from_stage1_pred(X_train_df, stage1_oof_pred_train)
    X_s2_train = pd.concat([X_train_df[base_feature_cols].reset_index(drop=True), s2_extra_train.reset_index(drop=True)], axis=1)
    y_s2_train = y_train - stage1_oof_pred_train  # residual target (no leakage: stage1_oof_pred_train is OOF)

    # Stage-2 fit/val selection: use val with stage1_final preds to build extra features
    stage1_pred_val = _safe_expm1(stage1_final.predict(X_val_df[base_feature_cols].fillna(0)))
    s2_extra_val = _stage2_features_from_stage1_pred(X_val_df, stage1_pred_val)
    X_s2_val = pd.concat([X_val_df[base_feature_cols].reset_index(drop=True), s2_extra_val.reset_index(drop=True)], axis=1)
    y_s2_val = y_val - stage1_pred_val
    # Combined strategy:
    # - only correct D+3/D+4 (later horizons)
    # - use strongly-regularized linear residual model (Ridge) to avoid over-correction
    from sklearn.linear_model import Ridge

    # Select later horizons for stage-2 fit
    h_train = X_train_df["horizon_day"].to_numpy()
    h_val = X_val_df["horizon_day"].to_numpy()
    mask_tr = (h_train >= 3)
    mask_va = (h_val >= 3)

    X2_tr = X_s2_train.loc[mask_tr].fillna(0)
    y2_tr = y_s2_train[mask_tr]
    X2_va = X_s2_val.loc[mask_va].fillna(0)
    y2_va = y_s2_val[mask_va]

    # alpha 越大正则越强；这里取较强正则，偏向“小修正”
    stage2 = Ridge(alpha=50.0, random_state=int(args.seed))
    stage2.fit(X2_tr, y2_tr)
    log("stage2 ridge fit done")

    # Stage-2 test inference
    s2_extra_test = _stage2_features_from_stage1_pred(X_test_df, stage1_pred_test)
    X_s2_test = pd.concat([X_test_df[base_feature_cols].reset_index(drop=True), s2_extra_test.reset_index(drop=True)], axis=1)
    resid_pred_test = stage2.predict(X_s2_test.fillna(0))
    # Only apply correction for D+3/D+4; keep D+1/D+2 as stage-1
    h_test = X_test_df["horizon_day"].to_numpy()
    stage2_pred_test = stage1_pred_test.copy()
    stage2_pred_test[h_test >= 3] = stage1_pred_test[h_test >= 3] + resid_pred_test[h_test >= 3]

    # Bias calibrator for D+1/D+2: do small grid search on VAL to avoid overfitting to TEST
    bias_key_candidates = [
        ("horizon_hour", "weekday", "is_holiday"),
        ("horizon_hour", "weekday", "is_workday"),
        ("horizon_hour", "weekday", "is_holiday", "is_workday"),
        ("horizon_hour", "weekday", "is_holiday", "month"),
    ]
    smooth_candidates = [0.0, 50.0, 200.0]

    # need val preds for calibration selection
    stage1_pred_val = _safe_expm1(stage1_final.predict(X_val_df[base_feature_cols].fillna(0)))
    h_val = X_val_df["horizon_day"].to_numpy()
    stage2_pred_val = stage1_pred_val.copy()
    stage2_pred_val[h_val >= 3] = stage1_pred_val[h_val >= 3] + stage2.predict(X_s2_val.fillna(0))[h_val >= 3]

    best_bias = {"keys": None, "smooth": None, "table": None, "val_mape": float("inf")}
    for keys in bias_key_candidates:
        if not all(k in X_train_df.columns for k in keys):
            continue
        for lam in smooth_candidates:
            table = _fit_bias_table(
                X_df=X_train_df,
                y_true=y_train,
                y_pred=stage1_oof_pred_train,
                horizon_days=(1, 2),
                keys=keys,
                clip_abs=200.0,
                smooth_lambda=lam,
            )
            pred_val_bias = _apply_bias_table(
                X_df=X_val_df,
                y_pred=stage2_pred_val,
                bias_table=table,
                horizon_days=(1, 2),
                keys=keys,
            )
            m = _reg_metrics(y_val, pred_val_bias)
            if float(m["MAPE"]) < best_bias["val_mape"]:
                best_bias = {"keys": keys, "smooth": lam, "table": table, "val_mape": float(m["MAPE"])}

    bias_table_12 = best_bias["table"]
    bias_keys = best_bias["keys"]
    stage2_bias_pred_test = _apply_bias_table(
        X_df=X_test_df,
        y_pred=stage2_pred_test,
        bias_table=bias_table_12,
        horizon_days=(1, 2),
        keys=bias_keys,
    )

    stacked_rows = _evaluate_pred_by_day(X_test_df, y_test, stage2_pred_test, "stacked_stage2")
    stacked2_rows = _evaluate_pred_by_day(X_test_df, y_test, stage2_bias_pred_test, "stacked_stage2_bias12")

    # Also record VAL metrics for selection transparency
    val_rows = []
    val_rows += _evaluate_pred_by_day(X_val_df, y_val, stage1_pred_val, "val_stage1_baseline")
    val_rows += _evaluate_pred_by_day(X_val_df, y_val, stage2_pred_val, "val_stacked_stage2")
    if bias_table_12 is not None:
        pred_val_bias = _apply_bias_table(X_val_df, stage2_pred_val, bias_table_12, (1, 2), bias_keys)
        val_rows += _evaluate_pred_by_day(X_val_df, y_val, pred_val_bias, "val_stacked_stage2_bias12")

    # Save outputs
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    out_model_root = Path(args.out_model_root)
    if not out_model_root.is_absolute():
        out_model_root = project_root / out_model_root
    ver_dir = out_model_root / "versions" / stamp
    cur_dir = out_model_root / "current"
    ver_dir.mkdir(parents=True, exist_ok=True)
    cur_dir.mkdir(parents=True, exist_ok=True)

    stage1_final.save_model(str(ver_dir / "stage1_model.json"))
    # Ridge uses pickle/joblib
    import joblib

    joblib.dump(stage2, ver_dir / "stage2_ridge.joblib")
    stage1_final.save_model(str(cur_dir / "stage1_model.json"))
    joblib.dump(stage2, cur_dir / "stage2_ridge.joblib")
    # bias table
    bias_table_12.to_csv(ver_dir / "bias_table_dplus1_dplus2.csv", index=False, encoding="utf-8-sig")
    bias_table_12.to_csv(cur_dir / "bias_table_dplus1_dplus2.csv", index=False, encoding="utf-8-sig")

    meta = {
        "latency_days": float(args.latency_days),
        "cutoff_hour": int(args.cutoff_hour),
        "base_feature_cols": base_feature_cols,
        "stage2_extra_feature_cols": list(_stage2_features_from_stage1_pred(X_train_df.head(96), np.zeros(96)).columns),
        "oof_folds": int(args.oof_folds),
        "split": {"refs_total": n, "refs_train": len(refs_train), "refs_val": len(refs_val), "refs_test": len(refs_test)},
        "selected_bias_keys": list(bias_keys) if bias_keys is not None else None,
        "selected_bias_smooth_lambda": float(best_bias["smooth"]) if best_bias.get("smooth") is not None else None,
        "selected_bias_val_mape": float(best_bias["val_mape"]) if np.isfinite(best_bias.get("val_mape", float("inf"))) else None,
        "note": "Stage-1 log-target; Stage-2 Ridge corrector for D+3/D+4; Bias-table for D+1/D+2 selected on VAL; Stage-1 OOF used to avoid leakage.",
    }
    (ver_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (cur_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    out_metrics_dir = Path(args.out_metrics_dir)
    if not out_metrics_dir.is_absolute():
        out_metrics_dir = project_root / out_metrics_dir
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_metrics_dir / f"xgb_shortterm_hourly_cutoff_relative_stacked_6_2_2_metrics_{stamp}.csv"
    pd.DataFrame(baseline_rows + stacked_rows + stacked2_rows + val_rows).to_csv(metrics_path, index=False, encoding="utf-8-sig")
    log(f"saved_model_version_dir={ver_dir}")
    log(f"saved_model_current_dir={cur_dir}")
    log(f"saved_metrics={metrics_path}")
    log("短周期训练完成")

    print(f"saved_model_version_dir={ver_dir}")
    print(f"saved_model_current_dir={cur_dir}")
    print(f"saved_metrics={metrics_path}")


if __name__ == "__main__":
    main()

