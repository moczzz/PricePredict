#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
交付版：用全量（或更长）数据更新长周期小时级模型，并保存版本化模型 + 指标留档。

输出目录（本交付包内）：
- models/versions/<timestamp>/*.txt
- models/current/*.txt  （同时更新一份“当前可用模型”）
- metrics/metrics_<timestamp>.csv
- metrics/metrics_history.csv （追加记录）
- predictions/pred_<reference_date>_M<horizon>_<timestamp>.csv （可选生成）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.utils.data_latency import apply_latency_cutoff_by_reference
from src.features.price_external_hourly import merge_external_hourly_features


DAYTYPE_WORKDAY = "workday"
DAYTYPE_SAT = "saturday"
DAYTYPE_SUN = "sunday"
DAYTYPE_HOLIDAY = "holiday"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Update longcycle hourly models (train+save+metrics)")
    p.add_argument("--data", required=True, help="训练数据路径（CSV/Parquet），含 datetime 与目标列")
    p.add_argument("--reference_date", required=True, help="预测参考日 D（YYYY-MM-DD），用于 D-6 12:00 截断")
    p.add_argument("--time_col", default="", help="时间列名，默认从 manifest.json 读取")
    p.add_argument("--target_col", default="", help="目标列名；为空则按候选列自动匹配")
    p.add_argument("--horizon_months", type=int, default=3, help="（可选）训练后顺便预测未来月数")
    p.add_argument("--no_predict", action="store_true", help="只更新模型不输出预测")
    return p.parse_args()


def _load_manifest(bundle_dir: Path) -> dict:
    return json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in [".parquet"]:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _pick_target_col(df: pd.DataFrame, target_col: str, candidates: List[str]) -> str:
    if target_col and target_col in df.columns:
        return target_col
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"找不到目标列。target_col={target_col}，候选={candidates}，实际列={list(df.columns)[:30]}")


def _ensure_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col])
    out["year"] = out[time_col].dt.year
    out["month"] = out[time_col].dt.month
    out["day"] = out[time_col].dt.day
    out["weekday"] = out[time_col].dt.dayofweek
    out["hour"] = out[time_col].dt.hour
    out["day_of_year"] = out[time_col].dt.dayofyear
    out["week_of_year"] = out[time_col].dt.isocalendar().week.astype(int)
    out["season"] = out["month"] % 12 // 3 + 1

    import holidays

    years = range(int(out["year"].min()), int(out["year"].max()) + 2)
    china_holidays = holidays.China(years=years)
    out["is_holiday"] = out[time_col].dt.date.isin(china_holidays).astype(int)
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    out["is_workday"] = ((out["weekday"] < 5) & (out["is_holiday"] == 0)).astype(int)
    return out


def _day_type_row(df: pd.DataFrame) -> pd.Series:
    dt = pd.Series(np.full(len(df), DAYTYPE_WORKDAY, dtype=object), index=df.index)
    dt[df["weekday"] == 5] = DAYTYPE_SAT
    dt[df["weekday"] == 6] = DAYTYPE_SUN
    dt[df["is_holiday"] == 1] = DAYTYPE_HOLIDAY
    return dt


def _add_lag_rolling_features(df: pd.DataFrame, time_col: str, target_col: str) -> pd.DataFrame:
    out = df.sort_values(time_col).copy()
    out["lag_7d"] = out[target_col].shift(7 * 24)
    out["lag_14d"] = out[target_col].shift(14 * 24)
    out["lag_28d"] = out[target_col].shift(28 * 24)
    out["roll_mean_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).mean().shift(1)
    out["roll_mean_30d"] = out[target_col].rolling(window=30 * 24, min_periods=7 * 24).mean().shift(1)
    out["roll_std_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).std().shift(1)
    return out


def _external_feature_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if "__" in str(c)]


def _train_one_model(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    val_ratio: float,
    lgb_cfg: Dict,
    seed: int,
    sample_weight=None,
) -> Tuple[lgb.Booster, Dict[str, float]]:
    df = df.sort_values("datetime")
    n = len(df)
    n_train = int(n * (1 - val_ratio))
    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train:]

    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df[target_col].values
    X_val = val_df[feature_cols].fillna(0)
    y_val = val_df[target_col].values

    params = {
        "learning_rate": lgb_cfg.get("learning_rate", 0.03),
        "num_leaves": int(lgb_cfg.get("num_leaves", 127)),
        "max_depth": int(lgb_cfg.get("max_depth", -1)),
        "feature_fraction": float(lgb_cfg.get("feature_fraction", 0.9)),
        "bagging_fraction": float(lgb_cfg.get("bagging_fraction", 0.9)),
        "bagging_freq": int(lgb_cfg.get("bagging_freq", 4)),
        "objective": lgb_cfg.get("objective", "regression"),
        "metric": lgb_cfg.get("metric", "rmse"),
        "seed": int(seed),
        "verbose": -1,
    }
    num_boost_round = int(lgb_cfg.get("n_estimators", 4000))
    early = int(lgb_cfg.get("early_stopping_rounds", 200))

    if sample_weight is not None:
        sw = np.asarray(sample_weight).reshape(-1)
        w_train = sw[:n_train]
        w_val = sw[n_train:]
    else:
        w_train = None
        w_val = None

    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, weight=w_val)
    callbacks = []
    if early > 0 and len(val_df) > 0:
        callbacks.append(lgb.early_stopping(early, verbose=False))

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )

    pred = model.predict(X_val, num_iteration=model.best_iteration) if len(val_df) else np.array([])
    mae = float(np.mean(np.abs(y_val - pred))) if len(pred) else float("nan")
    rmse = float(np.sqrt(np.mean((y_val - pred) ** 2))) if len(pred) else float("nan")
    denom = np.clip(np.abs(y_val), 1e-6, None) if len(pred) else np.array([])
    mape = float(np.mean(np.abs((y_val - pred) / denom)) * 100) if len(pred) else float("nan")
    return model, {"MAE": mae, "RMSE": rmse, "MAPE": mape, "n_train": int(len(train_df)), "n_val": int(len(val_df))}


def _forecast_iterative(
    history: pd.DataFrame,
    models: Dict[str, lgb.Booster],
    horizon_start: pd.Timestamp,
    horizon_end: pd.Timestamp,
    target_col: str,
    feature_cols: List[str],
) -> pd.DataFrame:
    hist = history.sort_values("datetime").copy()
    hist["day_type"] = _day_type_row(hist)

    fut = pd.DataFrame({"datetime": pd.date_range(horizon_start, horizon_end, freq="H")})
    fut = fut[fut["datetime"] < horizon_end].copy()
    fut = _ensure_time_features(fut, "datetime")
    fut["day_type"] = _day_type_row(fut)

    full = pd.concat([hist.assign(_is_future=0), fut.assign(_is_future=1, **{target_col: np.nan})], ignore_index=True)
    full = full.sort_values("datetime").reset_index(drop=True)

    base_feature_cols = [
        "year",
        "month",
        "day",
        "weekday",
        "hour",
        "day_of_year",
        "week_of_year",
        "season",
        "is_holiday",
        "is_weekend",
        "is_workday",
    ]

    idx_future = full.index[full["_is_future"] == 1].to_numpy()
    for i in idx_future:
        ext_cols = [c for c in full.columns if "__" in str(c)]
        window_df = full.loc[:i, ["datetime", target_col] + base_feature_cols + ext_cols + ["day_type"]].copy()
        window_df = _add_lag_rolling_features(window_df, time_col="datetime", target_col=target_col)
        row = window_df.iloc[-1]
        model = models.get(row["day_type"])
        if model is None:
            raise RuntimeError(f"缺少 day_type={row['day_type']} 的模型")
        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}])
        X_row = X_row.apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = float(model.predict(X_row, num_iteration=model.best_iteration)[0])
        full.at[i, target_col] = pred

    out = full[full["_is_future"] == 1].copy()
    out = out.rename(columns={target_col: "price_da_pred"})
    out["date"] = out["datetime"].dt.date.astype(str)
    out["hour"] = out["datetime"].dt.hour.astype(int)
    out["weekday"] = out["datetime"].dt.dayofweek.astype(int)
    out["is_holiday"] = out["is_holiday"].astype(int)
    out["is_workday"] = out["is_workday"].astype(int)
    return out[["datetime", "date", "hour", "weekday", "is_workday", "is_holiday", "day_type", "price_da_pred"]]


def main() -> None:
    bundle_dir = project_root / "price_longcycle_hourly_bundle"
    manifest = _load_manifest(bundle_dir)
    args = _parse_args()

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    df0 = _read_table(data_path)

    time_col = args.time_col or manifest.get("time_col", "datetime")
    if time_col not in df0.columns:
        raise ValueError(f"数据缺少时间列：{time_col}")
    target_col_src = _pick_target_col(df0, args.target_col, manifest.get("target_col_candidates", []))

    df0 = df0.rename(columns={time_col: "datetime", target_col_src: "y"}).copy()
    df0["datetime"] = pd.to_datetime(df0["datetime"])
    df0 = df0.dropna(subset=["datetime", "y"]).sort_values("datetime")

    # 训练配置默认值（来自 manifest）
    td = manifest.get("training_defaults", {})
    latency_days = float(td.get("data_latency_days", 5))
    cutoff_hour = int(td.get("cutoff_hour", 12))
    val_ratio = float(td.get("val_ratio", 0.2))
    seed = int(td.get("random_seed", 42))
    holiday_use_all = bool(td.get("holiday_model_use_all_samples", True))
    holiday_w = float(td.get("holiday_sample_weight", 5.0))
    non_holiday_w = float(td.get("non_holiday_sample_weight", 1.0))

    # LightGBM 参数：优先读原项目配置（如果存在）
    lgb_cfg = {}
    cfg_path = project_root / "configs" / "training" / "price_longcycle_hourly.yaml"
    if cfg_path.exists():
        try:
            from src.utils.config import load_config

            cfg = load_config(cfg_path)
            lgb_cfg = cfg.get("lightgbm", {}) or {}
        except Exception:
            lgb_cfg = {}

    reference_time = pd.Timestamp(args.reference_date).normalize()
    df_train = apply_latency_cutoff_by_reference(
        df=df0.rename(columns={"datetime": "datetime"}),
        time_col="datetime",
        reference_time=reference_time,
        latency_days=latency_days,
        cutoff_hour=cutoff_hour,
        desc="bundle训练数据",
    ).copy()

    df_train = _ensure_time_features(df_train, "datetime")
    df_train = merge_external_hourly_features(df_train, project_root, time_col="datetime")
    df_train["day_type"] = _day_type_row(df_train)
    df_train = _add_lag_rolling_features(df_train, time_col="datetime", target_col="y")

    base_feature_cols = manifest["feature_spec"]["base_feature_cols"]
    lag_roll_cols = manifest["feature_spec"]["lag_roll_cols"]
    ext_cols = _external_feature_cols(df_train)
    feature_cols = base_feature_cols + lag_roll_cols + ext_cols

    # 去掉历史不足行（与原脚本一致：至少 7 天以后）
    df_train = df_train.sort_values("datetime").iloc[7 * 24 :].copy()
    df_train = df_train.dropna(subset=["y"])

    models: Dict[str, lgb.Booster] = {}
    metrics_rows: List[dict] = []

    for day_type in [DAYTYPE_WORKDAY, DAYTYPE_SAT, DAYTYPE_SUN, DAYTYPE_HOLIDAY]:
        if day_type == DAYTYPE_HOLIDAY and holiday_use_all:
            sub = df_train.copy()
            sw = np.where(sub["day_type"].values == DAYTYPE_HOLIDAY, holiday_w, non_holiday_w).astype(float)
            model, m = _train_one_model(sub, feature_cols, "y", val_ratio, lgb_cfg, seed, sample_weight=sw)
        else:
            sub = df_train[df_train["day_type"] == day_type].copy()
            model, m = _train_one_model(sub, feature_cols, "y", val_ratio, lgb_cfg, seed)
        models[day_type] = model
        metrics_rows.append({"day_type": day_type, **m})

    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    version_dir = bundle_dir / "models" / "versions" / stamp
    current_dir = bundle_dir / "models" / "current"
    version_dir.mkdir(parents=True, exist_ok=True)
    current_dir.mkdir(parents=True, exist_ok=True)

    for day_type, model in models.items():
        fname = manifest["model_files"][day_type]
        p_ver = version_dir / fname
        p_cur = current_dir / fname
        model.save_model(str(p_ver))
        model.save_model(str(p_cur))

    meta = {
        "feature_cols": feature_cols,
        "base_feature_cols": base_feature_cols,
        "lag_roll_cols": lag_roll_cols,
        "external_feature_cols": ext_cols,
        "latency_days": latency_days,
        "cutoff_hour": cutoff_hour,
    }
    (version_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (current_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_dir = bundle_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / f"metrics_{stamp}.csv"
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False, encoding="utf-8-sig")

    # 追加 history
    hist_path = metrics_dir / "metrics_history.csv"
    row = {
        "timestamp": stamp,
        "reference_date": reference_time.strftime("%Y-%m-%d"),
        "data_path": str(data_path),
        "latency_days": latency_days,
        "cutoff_hour": cutoff_hour,
        "val_ratio": val_ratio,
        "seed": seed,
    }
    # 将各 day_type 的 MAPE 也写进一行，方便快速看
    for r in metrics_rows:
        dt = r["day_type"]
        row[f"{dt}_MAPE"] = r.get("MAPE")
        row[f"{dt}_MAE"] = r.get("MAE")
        row[f"{dt}_RMSE"] = r.get("RMSE")
        row[f"{dt}_n_val"] = r.get("n_val")

    if hist_path.exists():
        hist_df = pd.read_csv(hist_path)
        hist_df = pd.concat([hist_df, pd.DataFrame([row])], ignore_index=True)
    else:
        hist_df = pd.DataFrame([row])
    hist_df.to_csv(hist_path, index=False, encoding="utf-8-sig")

    print(f"saved_models_version_dir={version_dir}")
    print(f"saved_models_current_dir={current_dir}")
    print(f"saved_metrics={metrics_path}")
    print(f"metrics_history={hist_path}")

    if not args.no_predict:
        horizon_months = int(np.clip(args.horizon_months, 1, 3))
        horizon_start = reference_time
        horizon_end = horizon_start + pd.DateOffset(months=horizon_months)

        preds = _forecast_iterative(
            history=df_train.copy(),
            models=models,
            horizon_start=horizon_start,
            horizon_end=horizon_end,
            target_col="y",
            feature_cols=feature_cols,
        )
        pred_dir = bundle_dir / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_path = pred_dir / f"pred_{horizon_start.strftime('%Y%m%d')}_M{horizon_months}_{stamp}.csv"
        preds.to_csv(pred_path, index=False, encoding="utf-8-sig")
        print(f"saved_predictions={pred_path}")


if __name__ == "__main__":
    main()

