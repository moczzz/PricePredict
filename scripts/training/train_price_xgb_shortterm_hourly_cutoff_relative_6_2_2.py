#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train short-term hourly XGB (96h D+1~D+4) with cutoff-relative features only (<=D-5 12:00), 6:2:2 split by reference_date."
    )
    p.add_argument("--data", default="processed/price_data/price_cleaned.parquet", help="小时级历史数据（CSV/Parquet）")
    p.add_argument("--time_col", default="", help="时间列名（为空则尝试 datetime）")
    p.add_argument("--target_col", default="", help="目标列名（为空则按候选匹配）")
    p.add_argument("--latency_days", type=float, default=5.0)
    p.add_argument("--cutoff_hour", type=int, default=12)
    p.add_argument("--reference_start", default="", help="reference_date 起始（YYYY-MM-DD），为空则自动")
    p.add_argument("--reference_end", default="", help="reference_date 结束（YYYY-MM-DD），为空则自动")
    p.add_argument("--reference_stride_days", type=int, default=1, help="reference_date 步长（天）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_model_root", default="models/price_models/xgb_shortterm_hourly_cutoff_relative", help="模型输出目录根")
    p.add_argument("--out_metrics_dir", default="outputs/metrics/price", help="指标输出目录")
    return p.parse_args()


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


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
        # 需要 cutoff 时刻 y，以及 30d rolling 至少有窗口
        if cutoff - pd.Timedelta(hours=720 - 1) < dt_min:
            continue
        # 预测窗口真值要存在
        horizon_start = ref + pd.Timedelta(days=1)
        horizon_end = horizon_start + pd.Timedelta(hours=96)
        if horizon_end > dt_max:
            continue
        refs.append(ref)
    return refs


def _build_dataset(
    df: pd.DataFrame,
    refs: List[pd.Timestamp],
    latency_days: float,
    cutoff_hour: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    构造非递归多步数据集：每个 reference_date 产生 96 行（对应未来 96 小时）。
    历史特征全部在 cutoff 处计算（<=cutoff 的真实数据）。
    """
    from src.utils.data_latency import compute_d_minus_cutoff

    y_series = df.set_index("datetime")["y"].sort_index()

    # 预计算 rolling（全部基于真实历史，后续只取 cutoff 时刻的值）
    roll_mean_1d = y_series.rolling(window=24, min_periods=24).mean()
    roll_std_1d = y_series.rolling(window=24, min_periods=24).std()
    roll_mean_3d = y_series.rolling(window=72, min_periods=72).mean()
    roll_mean_7d = y_series.rolling(window=168, min_periods=168).mean()
    roll_std_7d = y_series.rolling(window=168, min_periods=168).std()
    roll_mean_30d = y_series.rolling(window=720, min_periods=720).mean()

    lag_hours = [0, 24, 48, 72, 168, 336, 672]

    rows: List[pd.DataFrame] = []
    ys: List[np.ndarray] = []
    for ref in refs:
        cutoff = compute_d_minus_cutoff(ref, latency_days=float(latency_days), cutoff_hour=int(cutoff_hour), tz=None)
        cutoff = pd.to_datetime(cutoff)
        if cutoff not in y_series.index:
            # 要求严格整点存在；若缺失则跳过
            continue

        # cutoff-relative lag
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

        # cutoff-relative rolling（窗口都截止到 cutoff）
        roll_vals = {
            "roll_mean_1d_to_cutoff": float(roll_mean_1d.loc[cutoff]),
            "roll_std_1d_to_cutoff": float(roll_std_1d.loc[cutoff]),
            "roll_mean_3d_to_cutoff": float(roll_mean_3d.loc[cutoff]),
            "roll_mean_7d_to_cutoff": float(roll_mean_7d.loc[cutoff]),
            "roll_std_7d_to_cutoff": float(roll_std_7d.loc[cutoff]),
            "roll_mean_30d_to_cutoff": float(roll_mean_30d.loc[cutoff]),
        }
        if not np.isfinite(list(roll_vals.values())).all():
            continue

        # 未来 96 小时行（只变化日历+步长，历史特征固定）
        horizon_start = ref + pd.Timedelta(days=1)
        fut_dt = pd.date_range(horizon_start, horizon_start + pd.Timedelta(hours=95), freq="H")
        cal = _calendar_features(pd.DatetimeIndex(fut_dt))
        cal["reference_date"] = ref
        cal["cutoff"] = cutoff
        cal["horizon_h"] = np.arange(1, 97, dtype=int)
        cal["horizon_day"] = ((cal["horizon_h"] - 1) // 24 + 1).astype(int)
        for k, v in {**lag_vals, **roll_vals}.items():
            cal[k] = v

        # label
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


def main() -> None:
    args = _parse_args()
    np.random.seed(int(args.seed))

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
    if len(refs) < 10:
        raise RuntimeError(f"可用 reference_date 太少：{len(refs)}")

    # 6:2:2 split by reference_date (time order)
    n = len(refs)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    n_test = n - n_train - n_val
    refs_train = refs[:n_train]
    refs_val = refs[n_train : n_train + n_val]
    refs_test = refs[n_train + n_val :]

    X_train_df, y_train = _build_dataset(df, refs_train, float(args.latency_days), int(args.cutoff_hour))
    X_val_df, y_val = _build_dataset(df, refs_val, float(args.latency_days), int(args.cutoff_hour))
    X_test_df, y_test = _build_dataset(df, refs_test, float(args.latency_days), int(args.cutoff_hour))
    if X_train_df.empty or X_val_df.empty or X_test_df.empty:
        raise RuntimeError("构造训练/验证/测试数据失败（可能小时不连续或窗口不足）。")

    # feature cols (exclude identifiers)
    drop_cols = {"datetime", "reference_date", "cutoff"}
    feature_cols = [c for c in X_train_df.columns if c not in drop_cols]

    import xgboost as xgb

    model = xgb.XGBRegressor(
        n_estimators=4000,
        learning_rate=0.03,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=int(args.seed),
        n_jobs=0,
    )
    model.fit(
        X_train_df[feature_cols].fillna(0),
        y_train,
        eval_set=[(X_val_df[feature_cols].fillna(0), y_val)],
        verbose=False,
    )

    pred_test = model.predict(X_test_df[feature_cols].fillna(0))
    overall = _reg_metrics(y_test, pred_test)

    # per-day metrics (D+1..D+4)
    test_out = X_test_df[["reference_date", "datetime", "horizon_day"]].copy()
    test_out["y_true"] = y_test
    test_out["y_pred"] = pred_test
    rows = [{"scope": "overall", **overall, "n": int(len(test_out))}]
    for d in [1, 2, 3, 4]:
        sub = test_out[test_out["horizon_day"] == d]
        m = _reg_metrics(sub["y_true"].values, sub["y_pred"].values)
        rows.append({"scope": f"D+{d}", **m, "n": int(len(sub))})
    metrics_df = pd.DataFrame(rows)

    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    out_model_root = Path(args.out_model_root)
    if not out_model_root.is_absolute():
        out_model_root = project_root / out_model_root
    ver_dir = out_model_root / "versions" / stamp
    cur_dir = out_model_root / "current"
    ver_dir.mkdir(parents=True, exist_ok=True)
    cur_dir.mkdir(parents=True, exist_ok=True)

    model.save_model(str(ver_dir / "model.json"))
    model.save_model(str(cur_dir / "model.json"))

    meta = {
        "latency_days": float(args.latency_days),
        "cutoff_hour": int(args.cutoff_hour),
        "feature_cols": feature_cols,
        "note": "cutoff-relative only; lag/rolling computed at cutoff and reused for all future 96 hours; non-recursive multi-step.",
        "split": {"refs_total": n, "refs_train": len(refs_train), "refs_val": len(refs_val), "refs_test": len(refs_test)},
    }
    (ver_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (cur_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    out_metrics_dir = Path(args.out_metrics_dir)
    if not out_metrics_dir.is_absolute():
        out_metrics_dir = project_root / out_metrics_dir
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_metrics_dir / f"xgb_shortterm_hourly_cutoff_relative_6_2_2_metrics_{stamp}.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    print(f"saved_model_version_dir={ver_dir}")
    print(f"saved_model_current_dir={cur_dir}")
    print(f"saved_metrics={metrics_path}")


if __name__ == "__main__":
    main()

