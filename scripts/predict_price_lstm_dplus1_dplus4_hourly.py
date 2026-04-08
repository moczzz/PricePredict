#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict D+1~D+4 hourly day-ahead price (96h) using LSTM, cutoff at D-5 12:00")
    p.add_argument("--history", default="processed/price_data/price_cleaned.parquet", help="历史小时数据（CSV/Parquet）")
    p.add_argument("--reference_date", required=True, help="预测参考日 D（YYYY-MM-DD）")
    p.add_argument("--time_col", default="", help="时间列名（为空则尝试 datetime）")
    p.add_argument(
        "--target_col",
        default="",
        help="目标列名（为空则按候选自动匹配：日前电价/��ǰ���/day_ahead_price/price_da_true）",
    )
    p.add_argument("--model_dir", default="models/price_models/lstm_dplus1_dplus4_hourly/current", help="模型目录（包含 model.pt/config.json）")
    p.add_argument("--out", default="", help="输出CSV路径（为空则写到 outputs/predictions/price/）")
    return p.parse_args()


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in [".parquet"]:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _pick_col(df: pd.DataFrame, preferred: str, candidates: List[str]) -> str:
    if preferred and preferred in df.columns:
        return preferred
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"找不到列：preferred={preferred} candidates={candidates} 实际列={list(df.columns)[:50]}")


def main() -> None:
    args = _parse_args()

    from src.utils.data_latency import compute_d_minus_cutoff
    from src.models.price_lstm_dplus1_4_hourly import (
        load_artifacts,
        build_model,
        _hourly_calendar_features,
        inverse_transform_price,
        transform_price,
        make_future_calendar_features,
    )

    hist_path = Path(args.history)
    if not hist_path.is_absolute():
        hist_path = project_root / hist_path
    df0 = _read_table(hist_path)

    time_col = _pick_col(df0, args.time_col, ["datetime", "时间", "date_time"])
    target_col = _pick_col(df0, args.target_col, ["日前电价", "��ǰ���", "day_ahead_price", "price_da_true"])

    df = df0[[time_col, target_col]].rename(columns={time_col: "datetime", target_col: "y"}).copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["datetime", "y"]).sort_values("datetime")

    ref = pd.to_datetime(args.reference_date).normalize()
    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = project_root / model_dir

    cfg, payload = load_artifacts(model_dir)

    # 严格执行：不可使用超过 D-5 12:00 的数据
    cutoff = compute_d_minus_cutoff(ref, latency_days=cfg.latency_days, cutoff_hour=cfg.cutoff_hour, tz=None)
    df_hist = df[df["datetime"] <= cutoff].copy()
    if df_hist.empty:
        raise RuntimeError(f"截至 cutoff={cutoff} 无可用历史数据。")

    # 输入窗口：以 min(cutoff, last_available) 为结尾，向前取 lookback_hours 连续小时
    x_end = min(cutoff, pd.to_datetime(df_hist["datetime"].max()))
    x_end = pd.to_datetime(x_end).floor("H")
    x_start = x_end - pd.Timedelta(hours=int(cfg.lookback_hours) - 1)
    x_dt = pd.date_range(x_start, x_end, freq="H")
    hist_win = df_hist[(df_hist["datetime"] >= x_start) & (df_hist["datetime"] <= x_end)].copy()
    hist_win = hist_win.sort_values("datetime")

    if len(hist_win) != int(cfg.lookback_hours) or not hist_win["datetime"].reset_index(drop=True).equals(pd.Series(x_dt)):
        raise RuntimeError(
            f"历史小时不连续或不足：需要 {cfg.lookback_hours} 条（{x_start}~{x_end}），实际={len(hist_win)}。"
        )

    x_cal = _hourly_calendar_features(pd.DatetimeIndex(x_dt))
    x_price = hist_win["y"].astype(float).to_numpy().reshape(-1, 1)
    x_feat = np.concatenate([x_price, x_cal.drop(columns=["datetime"]).to_numpy(dtype=float)], axis=1).astype(np.float32)

    # 归一化价格
    x_feat[:, 0] = transform_price(x_feat[:, 0], cfg.y_mean, cfg.y_std).astype(np.float32)

    fut_dt, fut_feat = make_future_calendar_features(ref, horizon_hours=cfg.horizon_hours, tz=None)
    fut_flat = fut_feat.reshape(1, -1).astype(np.float32)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    with torch.no_grad():
        xb = torch.from_numpy(x_feat[None, :, :]).to(device)
        fb = torch.from_numpy(fut_flat).to(device)
        pred_s = model(xb, fb).detach().cpu().numpy().reshape(-1)

    pred = inverse_transform_price(pred_s, cfg.y_mean, cfg.y_std).astype(float)

    out_df = pd.DataFrame({"datetime": pd.to_datetime(fut_dt), "price_da_pred": pred})
    out_df["reference_date"] = ref.strftime("%Y-%m-%d")

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = project_root / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = project_root / "outputs" / "predictions" / "price"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"price_lstm_dplus1_dplus4_hourly_pred_{ref.strftime('%Y%m%d')}_{stamp}.csv"

    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(str(out_path))


if __name__ == "__main__":
    main()

