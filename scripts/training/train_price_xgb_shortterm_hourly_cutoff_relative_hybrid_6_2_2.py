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
        description=(
            "Hybrid cutoff-relative short-term hourly models (no leakage):\n"
            "- Model48: specialized for D+1/D+2 (first 48 hours)\n"
            "- Model96: baseline for all 96 hours\n"
            "- Ridge corrector: applied only to D+3/D+4 using Stage-1 OOF predictions\n"
            "Split by reference_date 6:2:2; report metrics on full test set."
        )
    )
    p.add_argument("--data", default="processed/price_data/price_cleaned.parquet")
    p.add_argument("--time_col", default="")
    p.add_argument("--target_col", default="")
    p.add_argument("--latency_days", type=float, default=5.0)
    p.add_argument("--cutoff_hour", type=int, default=12)
    p.add_argument("--reference_start", default="")
    p.add_argument("--reference_end", default="")
    p.add_argument("--reference_stride_days", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--oof_folds", type=int, default=5)
    p.add_argument("--out_model_root", default="models/price_models/xgb_shortterm_hourly_cutoff_relative_hybrid")
    p.add_argument("--out_metrics_dir", default="outputs/metrics/price")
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


def _sin_cos(x: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    ang = 2.0 * np.pi * (x.astype(float) / float(period))
    return np.sin(ang), np.cos(ang)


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
        if cutoff - pd.Timedelta(hours=720 - 1) < dt_min:
            continue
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
    horizon_hours: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    from src.utils.data_latency import compute_d_minus_cutoff

    y_series = df.set_index("datetime")["y"].sort_index()

    # rolling stats ending at cutoff (true history only)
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
        if not np.isfinite(list(roll_vals.values())).all():
            continue

        # horizon features
        horizon_start = ref + pd.Timedelta(days=1)
        fut_dt = pd.date_range(horizon_start, horizon_start + pd.Timedelta(hours=horizon_hours - 1), freq="H")
        cal = _calendar_features(pd.DatetimeIndex(fut_dt))
        cal["reference_date"] = ref
        cal["cutoff"] = cutoff
        cal["horizon_h"] = np.arange(1, horizon_hours + 1, dtype=int)
        cal["horizon_day"] = ((cal["horizon_h"] - 1) // 24 + 1).astype(int)
        cal["horizon_hour"] = ((cal["horizon_h"] - 1) % 24).astype(int)
        hh_sin, hh_cos = _sin_cos(cal["horizon_hour"].to_numpy(), 24.0)
        cal["horizon_hour_sin"] = hh_sin
        cal["horizon_hour_cos"] = hh_cos

        for k, v in {**lag_vals, **roll_vals}.items():
            cal[k] = v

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
    out = pd.DataFrame(index=df_X.index)
    out["stage1_pred"] = stage1_pred.astype(float)

    tmp = df_X[["reference_date", "horizon_h"]].copy()
    tmp["stage1_pred"] = out["stage1_pred"].values
    tmp = tmp.sort_values(["reference_date", "horizon_h"]).reset_index(drop=False).rename(columns={"index": "_idx"})
    tmp["stage1_pred_lag1"] = tmp.groupby("reference_date")["stage1_pred"].shift(1)
    tmp["stage1_pred_lag24"] = tmp.groupby("reference_date")["stage1_pred"].shift(24)
    g = tmp.groupby("reference_date")["stage1_pred"]
    tmp["_s1_shift1"] = g.shift(1)
    tmp["stage1_pred_rollmean24"] = (
        tmp.groupby("reference_date")["_s1_shift1"].rolling(window=24, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    tmp["stage1_pred_rollstd24"] = (
        tmp.groupby("reference_date")["_s1_shift1"].rolling(window=24, min_periods=2).std().reset_index(level=0, drop=True)
    )
    tmp = tmp.set_index("_idx")
    out["stage1_pred_lag1"] = tmp["stage1_pred_lag1"]
    out["stage1_pred_lag24"] = tmp["stage1_pred_lag24"]
    out["stage1_pred_rollmean24"] = tmp["stage1_pred_rollmean24"]
    out["stage1_pred_rollstd24"] = tmp["stage1_pred_rollstd24"]
    return out.fillna(0.0)


def _fit_xgb(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray, seed: int):
    import xgboost as xgb

    model = xgb.XGBRegressor(
        n_estimators=5000,
        learning_rate=0.03,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=int(seed),
        n_jobs=0,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


def _oof_stage1_pred(
    df: pd.DataFrame,
    refs_train: List[pd.Timestamp],
    refs_val: List[pd.Timestamp],
    latency_days: float,
    cutoff_hour: int,
    base_feature_cols: List[str],
    folds: int,
    seed: int,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    X_train_df, y_train = _build_dataset(df, refs_train, latency_days, cutoff_hour, horizon_hours=96)
    if X_train_df.empty:
        raise RuntimeError("训练集构造失败")
    refs_sorted = list(refs_train)
    n = len(refs_sorted)
    folds = int(np.clip(folds, 2, 10))
    fold_sizes = [n // folds] * folds
    for i in range(n % folds):
        fold_sizes[i] += 1
    boundaries = np.cumsum([0] + fold_sizes)
    oof = np.full(len(X_train_df), np.nan, dtype=float)
    ref_col = X_train_df["reference_date"]

    for fi in range(folds):
        start = int(boundaries[fi])
        end = int(boundaries[fi + 1])
        fold_refs = refs_sorted[start:end]
        train_refs = refs_sorted[:start]
        if len(train_refs) < max(10, int(0.05 * n)) or not fold_refs:
            continue
        X_tr_df, y_tr = _build_dataset(df, train_refs, latency_days, cutoff_hour, horizon_hours=96)
        X_va_df, y_va = _build_dataset(df, fold_refs, latency_days, cutoff_hour, horizon_hours=96)
        if X_tr_df.empty or X_va_df.empty:
            continue
        m = _fit_xgb(
            X_tr_df[base_feature_cols].fillna(0),
            y_tr,
            X_va_df[base_feature_cols].fillna(0),
            y_va,
            seed=seed + fi,
        )
        pred_va = m.predict(X_va_df[base_feature_cols].fillna(0))
        idx = X_train_df.index[ref_col.isin(fold_refs)].to_numpy()
        if len(idx) == len(pred_va):
            oof[idx] = pred_va

    if np.any(~np.isfinite(oof)):
        # fill with model trained on full train (using val as eval_set)
        X_val_df, y_val = _build_dataset(df, refs_val, latency_days, cutoff_hour, horizon_hours=96) if refs_val else (pd.DataFrame(), np.array([]))
        if X_val_df.empty:
            cut = int(len(X_train_df) * 0.8)
            m_full = _fit_xgb(
                X_train_df[base_feature_cols].fillna(0).iloc[:cut],
                y_train[:cut],
                X_train_df[base_feature_cols].fillna(0).iloc[cut:],
                y_train[cut:],
                seed=seed,
            )
        else:
            m_full = _fit_xgb(
                X_train_df[base_feature_cols].fillna(0),
                y_train,
                X_val_df[base_feature_cols].fillna(0),
                y_val,
                seed=seed,
            )
        pred_full = m_full.predict(X_train_df[base_feature_cols].fillna(0))
        oof = np.where(np.isfinite(oof), oof, pred_full)

    return X_train_df, y_train, oof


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
    refs = _valid_reference_dates(dt_min, dt_max, float(args.latency_days), int(args.cutoff_hour), ref_start, ref_end, int(args.reference_stride_days))
    if len(refs) < 50:
        raise RuntimeError(f"可用 reference_date 太少：{len(refs)}")

    n = len(refs)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    refs_train = refs[:n_train]
    refs_val = refs[n_train : n_train + n_val]
    refs_test = refs[n_train + n_val :]

    # Build once to get feature cols
    X_train_tmp, _ = _build_dataset(df, refs_train[:5], float(args.latency_days), int(args.cutoff_hour), horizon_hours=96)
    drop_cols = {"datetime", "reference_date", "cutoff"}
    base_feature_cols = [c for c in X_train_tmp.columns if c not in drop_cols]

    # Model48 (D+1/D+2)
    X48_train, y48_train = _build_dataset(df, refs_train, float(args.latency_days), int(args.cutoff_hour), horizon_hours=48)
    X48_val, y48_val = _build_dataset(df, refs_val, float(args.latency_days), int(args.cutoff_hour), horizon_hours=48)
    X48_test, y48_test = _build_dataset(df, refs_test, float(args.latency_days), int(args.cutoff_hour), horizon_hours=48)
    if X48_train.empty or X48_val.empty or X48_test.empty:
        raise RuntimeError("48h 数据集构造失败")

    model48 = _fit_xgb(
        X48_train[base_feature_cols].fillna(0),
        y48_train,
        X48_val[base_feature_cols].fillna(0),
        y48_val,
        seed=int(args.seed) + 48,
    )
    pred48_test = model48.predict(X48_test[base_feature_cols].fillna(0))

    # Model96 + combined corrector (D+3/D+4)
    # OOF predictions for train to fit Ridge residual corrector
    X96_train, y96_train, s1_oof_train = _oof_stage1_pred(
        df=df,
        refs_train=refs_train,
        refs_val=refs_val,
        latency_days=float(args.latency_days),
        cutoff_hour=int(args.cutoff_hour),
        base_feature_cols=base_feature_cols,
        folds=int(args.oof_folds),
        seed=int(args.seed),
    )
    X96_val, y96_val = _build_dataset(df, refs_val, float(args.latency_days), int(args.cutoff_hour), horizon_hours=96)
    X96_test, y96_test = _build_dataset(df, refs_test, float(args.latency_days), int(args.cutoff_hour), horizon_hours=96)
    if X96_val.empty or X96_test.empty:
        raise RuntimeError("96h val/test 构造失败")

    s1_final = _fit_xgb(
        pd.concat([X96_train, X96_val], ignore_index=True)[base_feature_cols].fillna(0),
        np.concatenate([y96_train, y96_val], axis=0),
        X96_val[base_feature_cols].fillna(0),
        y96_val,
        seed=int(args.seed),
    )
    s1_pred_test = s1_final.predict(X96_test[base_feature_cols].fillna(0))

    # Ridge corrector on D+3/D+4 only, residual target
    from sklearn.linear_model import Ridge
    import joblib

    s2_extra_train = _stage2_features_from_stage1_pred(X96_train, s1_oof_train)
    X_s2_train = pd.concat([X96_train[base_feature_cols].reset_index(drop=True), s2_extra_train.reset_index(drop=True)], axis=1)
    y_res_train = y96_train - s1_oof_train
    mask_tr = (X96_train["horizon_day"].to_numpy() >= 3)

    s1_pred_val = s1_final.predict(X96_val[base_feature_cols].fillna(0))
    s2_extra_val = _stage2_features_from_stage1_pred(X96_val, s1_pred_val)
    X_s2_val = pd.concat([X96_val[base_feature_cols].reset_index(drop=True), s2_extra_val.reset_index(drop=True)], axis=1)
    y_res_val = y96_val - s1_pred_val
    mask_va = (X96_val["horizon_day"].to_numpy() >= 3)

    ridge = Ridge(alpha=50.0, random_state=int(args.seed))
    ridge.fit(X_s2_train.loc[mask_tr].fillna(0), y_res_train[mask_tr])

    # apply correction to test for D+3/D+4
    s2_extra_test = _stage2_features_from_stage1_pred(X96_test, s1_pred_test)
    X_s2_test = pd.concat([X96_test[base_feature_cols].reset_index(drop=True), s2_extra_test.reset_index(drop=True)], axis=1)
    resid_test = ridge.predict(X_s2_test.fillna(0))
    hybrid96_pred = s1_pred_test.copy()
    mask_te = (X96_test["horizon_day"].to_numpy() >= 3)
    hybrid96_pred[mask_te] = s1_pred_test[mask_te] + resid_test[mask_te]

    # Final HYBRID: use model48 for D+1/D+2, and hybrid96 for D+3/D+4
    # Build full 96h test output
    test_out = X96_test[["horizon_day"]].copy()
    test_out["y_true"] = y96_test
    test_out["pred_stage1_96"] = s1_pred_test
    test_out["pred_hybrid96"] = hybrid96_pred

    # insert 48h preds into a 96h vector for the same refs_test order
    # X48_test is built per ref with 48 rows; its order should match X96_test first 48 rows of each ref.
    # We'll map by (reference_date, horizon_h) for safety.
    m48 = X48_test[["reference_date", "horizon_h"]].copy()
    m48["pred48"] = pred48_test
    m96 = X96_test[["reference_date", "horizon_h"]].copy()
    base = m96.merge(m48, on=["reference_date", "horizon_h"], how="left")
    pred_hybrid = hybrid96_pred.copy()
    # replace first 48 hours where pred48 exists
    mask48 = base["pred48"].notna().to_numpy()
    pred_hybrid[mask48] = base.loc[mask48, "pred48"].to_numpy(dtype=float)

    # Metrics
    rows = []
    # baseline: stage1 96
    rows.append({"model": "stage1_96", "scope": "overall", **_reg_metrics(y96_test, s1_pred_test)})
    for d in [1, 2, 3, 4]:
        sub = test_out[test_out["horizon_day"] == d]
        rows.append({"model": "stage1_96", "scope": f"D+{d}", **_reg_metrics(sub["y_true"].values, sub["pred_stage1_96"].values)})

    # hybrid96 (only correct 3/4)
    rows.append({"model": "hybrid96_correct34", "scope": "overall", **_reg_metrics(y96_test, hybrid96_pred)})
    for d in [1, 2, 3, 4]:
        sub = test_out[test_out["horizon_day"] == d]
        rows.append({"model": "hybrid96_correct34", "scope": f"D+{d}", **_reg_metrics(sub["y_true"].values, (sub["pred_hybrid96"]).values)})

    # final hybrid (48 for 1/2, corrected 3/4)
    rows.append({"model": "hybrid48_12_plus_correct34", "scope": "overall", **_reg_metrics(y96_test, pred_hybrid)})
    for d in [1, 2, 3, 4]:
        maskd = (X96_test["horizon_day"].to_numpy() == d)
        rows.append({"model": "hybrid48_12_plus_correct34", "scope": f"D+{d}", **_reg_metrics(y96_test[maskd], pred_hybrid[maskd])})

    # Save models + metrics
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    out_model_root = Path(args.out_model_root)
    if not out_model_root.is_absolute():
        out_model_root = project_root / out_model_root
    ver_dir = out_model_root / "versions" / stamp
    cur_dir = out_model_root / "current"
    ver_dir.mkdir(parents=True, exist_ok=True)
    cur_dir.mkdir(parents=True, exist_ok=True)

    model48.save_model(str(ver_dir / "model48.json"))
    s1_final.save_model(str(ver_dir / "model96_stage1.json"))
    joblib.dump(ridge, ver_dir / "ridge_correct34.joblib")
    model48.save_model(str(cur_dir / "model48.json"))
    s1_final.save_model(str(cur_dir / "model96_stage1.json"))
    joblib.dump(ridge, cur_dir / "ridge_correct34.joblib")

    meta = {
        "latency_days": float(args.latency_days),
        "cutoff_hour": int(args.cutoff_hour),
        "base_feature_cols": base_feature_cols,
        "oof_folds": int(args.oof_folds),
        "split": {"refs_total": n, "refs_train": len(refs_train), "refs_val": len(refs_val), "refs_test": len(refs_test)},
        "note": "Hybrid: model48 used for D+1/D+2; model96 stage1 + ridge residual corrector for D+3/D+4; no leakage (cutoff-relative features).",
    }
    (ver_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (cur_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    out_metrics_dir = Path(args.out_metrics_dir)
    if not out_metrics_dir.is_absolute():
        out_metrics_dir = project_root / out_metrics_dir
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_metrics_dir / f"xgb_shortterm_hourly_cutoff_relative_hybrid_6_2_2_metrics_{stamp}.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False, encoding="utf-8-sig")

    print(f"saved_model_version_dir={ver_dir}")
    print(f"saved_model_current_dir={cur_dir}")
    print(f"saved_metrics={metrics_path}")


if __name__ == "__main__":
    main()

