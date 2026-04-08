#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))


DAYTYPE_WORKDAY = "workday"
DAYTYPE_SAT = "saturday"
DAYTYPE_SUN = "sunday"
DAYTYPE_HOLIDAY = "holiday"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train short-term hourly XGB for D+1~D+4 (96h), wide-table 6:2:2 split, then report D+1..D+4 metrics."
    )
    p.add_argument("--data", default="processed/price_data/price_cleaned.parquet", help="小时级历史数据")
    p.add_argument("--time_col", default="", help="时间列名（为空则尝试 datetime）")
    p.add_argument("--target_col", default="", help="目标列名（为空则按候选匹配）")
    p.add_argument("--latency_days", type=float, default=5.0)
    p.add_argument("--cutoff_hour", type=int, default=12)
    p.add_argument("--reference_start", default="", help="reference_date 起始（YYYY-MM-DD），为空则自动")
    p.add_argument("--reference_end", default="", help="reference_date 结束（YYYY-MM-DD），为空则自动")
    p.add_argument("--reference_stride_days", type=int, default=1, help="reference_date 步长（天）")
    p.add_argument("--eval_ref_stride_days", type=int, default=7, help="多步预测评估时 reference_date 步长（天）")
    p.add_argument("--max_eval_refs", type=int, default=30, help="最多评估多少个 reference_date（避免太慢）")
    p.add_argument("--val_ratio", type=float, default=0.2, help="xgb 内部 eval_set 使用的 val 分数（配合早停；这里主要保持一致性）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_model_root", default="models/price_models/xgb_shortterm_hourly_singlemodel", help="模型输出目录根")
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
    # 兜底：如果有 datetime 和第二列，通常第二列是价格
    if len(df.columns) >= 2:
        return df.columns[1]
    raise ValueError(f"找不到列：preferred={preferred} candidates={candidates} 实际列={list(df.columns)}")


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

    # 短期滞后
    out["lag_1d"] = out[target_col].shift(1 * 24)
    out["lag_2d"] = out[target_col].shift(2 * 24)
    out["lag_3d"] = out[target_col].shift(3 * 24)
    out["roll_mean_1d"] = out[target_col].rolling(window=1 * 24, min_periods=12).mean().shift(1)
    out["roll_std_1d"] = out[target_col].rolling(window=1 * 24, min_periods=12).std().shift(1)
    out["roll_mean_3d"] = out[target_col].rolling(window=3 * 24, min_periods=24).mean().shift(1)

    # 保留一点中期信息（沿用之前“效果最好的”特征集，避免模型因缺失太多信息而崩）
    out["lag_7d"] = out[target_col].shift(7 * 24)
    out["lag_14d"] = out[target_col].shift(14 * 24)
    out["lag_28d"] = out[target_col].shift(28 * 24)
    out["roll_mean_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).mean().shift(1)
    out["roll_mean_30d"] = out[target_col].rolling(window=30 * 24, min_periods=7 * 24).mean().shift(1)
    out["roll_std_7d"] = out[target_col].rolling(window=7 * 24, min_periods=24).std().shift(1)
    return out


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
    df: pd.DataFrame,
    reference_stride_days: int,
    reference_start: Optional[pd.Timestamp],
    reference_end: Optional[pd.Timestamp],
    latency_days: float,
    cutoff_hour: int,
    min_lookback_days: int = 28,
) -> List[pd.Timestamp]:
    dt = pd.to_datetime(df["datetime"])
    dmin = dt.min().normalize()
    dmax = dt.max().normalize()

    s = reference_start.normalize() if reference_start is not None else dmin
    e = reference_end.normalize() if reference_end is not None else dmax
    if e < s:
        return []

    # 简单可行性：保证 cutoff 之前至少有 min_lookback_days，并保证预测窗口真值存在
    valid: List[pd.Timestamp] = []
    for ref in pd.date_range(s, e, freq=f"{max(int(reference_stride_days),1)}D"):
        ref = pd.to_datetime(ref).normalize()
        cutoff = (ref - pd.Timedelta(days=float(latency_days))) + pd.Timedelta(hours=int(cutoff_hour))
        need_hist_start = cutoff - pd.Timedelta(days=min_lookback_days)
        horizon_start = ref + pd.Timedelta(days=1)
        horizon_end = horizon_start + pd.Timedelta(hours=96)
        if need_hist_start < dt.min():
            continue
        if horizon_end > dt.max():
            continue
        valid.append(ref)
    return valid


def main() -> None:
    args = _parse_args()
    np.random.seed(int(args.seed))

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    df0 = _read_table(data_path)

    time_col = _pick_col(df0, args.time_col, ["datetime", "时间", "date_time"])
    target_col_src = _pick_col(df0, args.target_col, ["日前电价", "��ǰ���", "day_ahead_price", "price_da_true"])

    df0 = df0.rename(columns={time_col: "datetime", target_col_src: "y"}).copy()
    df0["datetime"] = pd.to_datetime(df0["datetime"])
    df0["y"] = pd.to_numeric(df0["y"], errors="coerce")
    df0 = df0.dropna(subset=["datetime", "y"]).sort_values("datetime")

    from src.utils.data_latency import apply_latency_cutoff_by_reference

    ref_start = pd.to_datetime(args.reference_start) if args.reference_start else None
    ref_end = pd.to_datetime(args.reference_end) if args.reference_end else None

    valid_refs = _valid_reference_dates(
        df=df0,
        reference_stride_days=int(args.reference_stride_days),
        reference_start=ref_start,
        reference_end=ref_end,
        latency_days=float(args.latency_days),
        cutoff_hour=int(args.cutoff_hour),
        min_lookback_days=28,
    )
    if len(valid_refs) < 5:
        raise RuntimeError(f"可用 reference_date 太少：{len(valid_refs)}；请调整 reference_start/reference_end。")

    n = len(valid_refs)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    n_test = n - n_train - n_val
    if n_test <= 0:
        raise RuntimeError("test 划分后数量为0，请增大可用参考日期范围。")

    refs_train = valid_refs[:n_train]
    refs_val = valid_refs[n_train : n_train + n_val]
    refs_test = valid_refs[n_train + n_val :]

    # 训练数据可见窗口：用最后一个 train reference_date 的 cutoff
    asof_ref = refs_train[-1]
    df_avail = apply_latency_cutoff_by_reference(
        df=df0,
        time_col="datetime",
        reference_time=asof_ref,
        latency_days=float(args.latency_days),
        cutoff_hour=int(args.cutoff_hour),
        desc="短期XGB训练可见窗口",
    ).copy()

    df_avail = _ensure_time_features(df_avail, "datetime")
    df_avail["day_type"] = _day_type_row(df_avail)
    df_avail = _add_lag_rolling_features(df_avail, time_col="datetime", target_col="y")
    df_avail = df_avail.sort_values("datetime").iloc[28 * 24 :].copy()
    df_avail = df_avail.dropna(subset=["y"])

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
    lag_roll_cols = [
        "lag_1d",
        "lag_2d",
        "lag_3d",
        "roll_mean_1d",
        "roll_std_1d",
        "roll_mean_3d",
        "lag_7d",
        "lag_14d",
        "lag_28d",
        "roll_mean_7d",
        "roll_mean_30d",
        "roll_std_7d",
    ]
    feature_cols = base_feature_cols + lag_roll_cols

    # 宽表 6:2:2：在可见窗口内按时间切分样本行
    df_avail = df_avail.sort_values("datetime").reset_index(drop=True)
    X = df_avail[feature_cols].fillna(0)
    y = df_avail["y"].values
    nrows = len(df_avail)
    n_tr = int(nrows * 0.6)
    n_va = int(nrows * 0.2)
    n_te = nrows - n_tr - n_va
    if n_te <= 0:
        raise RuntimeError("宽表测试集为0，请检查可见窗口长度。")

    X_train, y_train = X.iloc[:n_tr], y[:n_tr]
    X_val, y_val = X.iloc[n_tr : n_tr + n_va], y[n_tr : n_tr + n_va]
    X_test, y_test = X.iloc[n_tr + n_va :], y[n_tr + n_va :]

    import xgboost as xgb

    model = xgb.XGBRegressor(
        n_estimators=2500,
        learning_rate=0.03,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=int(args.seed),
        n_jobs=0,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    pred_test = model.predict(X_test)
    one_step_metrics = _reg_metrics(y_test, pred_test)

    # 多步滚动预测：对 test reference_date 做抽样评估（避免太慢）
    from src.utils.data_latency import compute_d_minus_cutoff

    horizon_hours = 96
    horizon_days = [1, 2, 3, 4]

    # 评估用 reference_date 抽样
    refs_test_eval = refs_test[:: max(1, int(args.eval_ref_stride_days))]
    refs_test_eval = refs_test_eval[: int(args.max_eval_refs)]
    if len(refs_test_eval) == 0:
        refs_test_eval = refs_test[: min(5, len(refs_test))]

    # 真实值加载
    true_df = df0[["datetime", "y"]].copy()

    test_window_metrics: List[Dict[str, float]] = []
    for ref in refs_test_eval:
        cutoff = compute_d_minus_cutoff(
            reference_time=ref,
            latency_days=float(args.latency_days),
            cutoff_hour=int(args.cutoff_hour),
            tz=None,
        )
        hist = true_df[true_df["datetime"] <= cutoff].copy()
        # 构造预测窗口：用现成预测脚本逻辑会慢，这里复用 prediction script 的预测结果方式
        # 为了保持一致与减少代码，直接调用已有预测脚本生成 CSV。
        # （调用预测脚本会有文件IO，但整体可控，因为我们评估抽样较少。）
    # 由于上面为保持代码简洁，我们直接用 prediction 脚本输出并读回 metrics
    # 这里改成子进程调用，避免重复实现迭代逻辑。
    import subprocess
    tmp_pred_dir = project_root / "outputs" / "predictions" / "price" / "_tmp_eval_xgb_shortterm"
    tmp_pred_dir.mkdir(parents=True, exist_ok=True)

    # 保存模型到一个临时目录以便预测脚本读取
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    model_dir = Path(args.out_model_root)
    if not model_dir.is_absolute():
        model_dir = project_root / model_dir
    version_dir = model_dir / "versions" / stamp
    current_dir = model_dir / "current"
    version_dir.mkdir(parents=True, exist_ok=True)
    if current_dir.exists():
        import shutil

        shutil.rmtree(current_dir)
    current_dir.mkdir(parents=True, exist_ok=True)

    # 单模型保存为 all.json
    import shutil as _shutil

    model_file_ver = version_dir / "price_xgb_hourly_all.json"
    model_file_cur = current_dir / "price_xgb_hourly_all.json"
    model.save_model(str(model_file_ver))
    model.save_model(str(model_file_cur))
    meta = {
        "reference_date": str(asof_ref.date()),
        "latency_days": float(args.latency_days),
        "cutoff_hour": int(args.cutoff_hour),
        "single_model": True,
        "seed": int(args.seed),
        "feature_cols": feature_cols,
        "model_files": {"all": "price_xgb_hourly_all.json"},
    }
    (version_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (current_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 在临时预测目录中逐 reference_date 输出
    multi_step_metrics_rows: List[Dict[str, float]] = []
    for ref in refs_test_eval:
        out_csv = tmp_pred_dir / f"pred_{ref.strftime('%Y%m%d')}.csv"
        cmd = [
            sys.executable,
            "scripts/predict_price_xgb_dplus1_dplus4_hourly.py",
            "--reference_date",
            ref.strftime("%Y-%m-%d"),
            "--model_dir",
            str(current_dir),
            "--out",
            str(out_csv.relative_to(project_root)),
        ]
        # 不用 --calc_metrics（它会重新加载真值列名，且更慢），我们自己算 metrics
        subprocess.run(cmd, cwd=str(project_root), check=True, stdout=subprocess.DEVNULL)

        pred_df = pd.read_csv(out_csv)
        pred_df["datetime"] = pd.to_datetime(pred_df["datetime"])

        hs = ref + pd.Timedelta(days=1)
        he = hs + pd.Timedelta(hours=horizon_hours)
        tv = true_df[(true_df["datetime"] >= hs) & (true_df["datetime"] < he)].copy()
        m = pred_df[["datetime", "price_da_pred"]].merge(tv, on="datetime", how="left")
        overall = _reg_metrics(m["y"].values, m["price_da_pred"].values)

        row = {"reference_date": ref.strftime("%Y-%m-%d"), **{f"overall_{k}": v for k, v in overall.items()}}

        for di in horizon_days:
            ds = ref + pd.Timedelta(days=di)
            de = ds + pd.Timedelta(days=1)
            md = m[(m["datetime"] >= ds) & (m["datetime"] < de)]
            dmet = _reg_metrics(md["y"].values, md["price_da_pred"].values)
            row.update({f"{di}d_{k}": v for k, v in dmet.items()})
        multi_step_metrics_rows.append(row)

    # 汇总多步指标：对 reference_date 做平均
    def _mean_on_key(rows: List[Dict[str, float]], key: str) -> float:
        arr = [r.get(key) for r in rows if r.get(key) is not None]
        arr = [x for x in arr if np.isfinite(x)]
        return float(np.mean(arr)) if arr else float("nan")

    summary = {
        "asof_ref": asof_ref.strftime("%Y-%m-%d"),
        "refs_train_count": len(refs_train),
        "refs_val_count": len(refs_val),
        "refs_test_count": len(refs_test),
        "refs_test_eval_count": len(refs_test_eval),
        "one_step_test_MAE": one_step_metrics["MAE"],
        "one_step_test_RMSE": one_step_metrics["RMSE"],
        "one_step_test_MAPE": one_step_metrics["MAPE"],
    }

    # overall
    summary.update(
        {
            "multi_overall_MAE": _mean_on_key(multi_step_metrics_rows, "overall_MAE"),
            "multi_overall_RMSE": _mean_on_key(multi_step_metrics_rows, "overall_RMSE"),
            "multi_overall_MAPE": _mean_on_key(multi_step_metrics_rows, "overall_MAPE"),
        }
    )
    for di in horizon_days:
        summary[f"multi_D+{di}_MAE"] = _mean_on_key(multi_step_metrics_rows, f"{di}d_MAE")
        summary[f"multi_D+{di}_RMSE"] = _mean_on_key(multi_step_metrics_rows, f"{di}d_RMSE")
        summary[f"multi_D+{di}_MAPE"] = _mean_on_key(multi_step_metrics_rows, f"{di}d_MAPE")

    out_metrics_dir = Path(args.out_metrics_dir)
    if not out_metrics_dir.is_absolute():
        out_metrics_dir = project_root / out_metrics_dir
    out_metrics_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_metrics_dir / f"xgb_shortterm_hourly_6_2_2_metrics_{stamp}.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 也输出 per-ref 行（便于你看波动）
    per_ref_path = out_metrics_dir / f"xgb_shortterm_hourly_6_2_2_multi_step_per_ref_{stamp}.csv"
    pd.DataFrame(multi_step_metrics_rows).to_csv(per_ref_path, index=False, encoding="utf-8-sig")

    print(f"saved_metrics={metrics_path}")
    print(f"saved_per_ref={per_ref_path}")


if __name__ == "__main__":
    main()

