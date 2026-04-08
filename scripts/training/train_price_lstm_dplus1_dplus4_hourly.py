#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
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


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LSTM for D+1~D+4 hourly day-ahead price (96h), with D-5 12:00 cutoff")
    p.add_argument("--data", default="processed/price_data/price_cleaned.parquet", help="小时级历史数据（CSV/Parquet）")
    p.add_argument("--time_col", default="", help="时间列名（为空则尝试 datetime）")
    p.add_argument(
        "--target_col",
        default="",
        help="目标列名（为空则按候选自动匹配：日前电价/��ǰ���/day_ahead_price/price_da_true）",
    )
    p.add_argument("--reference_start", default="", help="训练样本 reference_date 起始（YYYY-MM-DD）")
    p.add_argument("--reference_end", default="", help="训练样本 reference_date 结束（YYYY-MM-DD）")
    p.add_argument("--lookback_days", type=int, default=30, help="输入历史窗口天数（默认30天=720小时）")
    p.add_argument("--stride_days", type=int, default=1, help="reference_date 取样步长（天）")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden_size", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--test_ratio", type=float, default=0.1)
    p.add_argument("--out_root", default="models/price_models/lstm_dplus1_dplus4_hourly", help="模型输出目录根")
    p.add_argument("--device", default="", help="cpu/cuda；为空则自动")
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
    np.random.seed(int(args.seed))

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    df0 = _read_table(data_path)

    time_col = _pick_col(df0, args.time_col, ["datetime", "时间", "date_time"])
    target_col = _pick_col(df0, args.target_col, ["日前电价", "��ǰ���", "day_ahead_price", "price_da_true"])

    df = df0[[time_col, target_col]].rename(columns={time_col: "datetime", target_col: "y"}).copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["datetime", "y"]).sort_values("datetime")

    from src.models.price_lstm_dplus1_4_hourly import (
        LstmDplus1Dplus4Config,
        build_reference_dates,
        build_supervised_dataset,
        fit_price_scaler,
        transform_price,
        make_future_calendar_features,
        build_model,
        save_artifacts,
    )

    cfg = LstmDplus1Dplus4Config(
        lookback_hours=int(args.lookback_days) * 24,
        horizon_hours=96,
        latency_days=5.0,
        cutoff_hour=12,
        reference_stride_days=int(args.stride_days),
        hidden_size=int(args.hidden_size),
        num_layers=int(args.num_layers),
        dropout=float(args.dropout),
        lr=float(args.lr),
        batch_size=int(args.batch_size),
        max_epochs=int(args.epochs),
        seed=int(args.seed),
    )

    refs = build_reference_dates(
        df=df,
        time_col="datetime",
        start=args.reference_start or None,
        end=args.reference_end or None,
        stride_days=cfg.reference_stride_days,
    )
    if not refs:
        raise RuntimeError("没有可用的 reference_dates，请检查 reference_start/reference_end 或数据日期范围。")

    X, Y, refs_ok = build_supervised_dataset(df, refs, cfg, time_col="datetime", target_col="y", tz=None)
    if len(refs_ok) == 0:
        raise RuntimeError("构造监督样本失败（可能小时数据不连续，或窗口不足）。")

    # 时间序 split（按 reference_date 顺序）
    n = len(refs_ok)
    n_test = int(round(n * float(args.test_ratio)))
    n_val = int(round(n * float(args.val_ratio)))
    n_train = max(n - n_val - n_test, 1)
    n_val = max(min(n_val, n - n_train), 0)
    n_test = max(n - n_train - n_val, 0)

    X_train, Y_train = X[:n_train], Y[:n_train]
    X_val, Y_val = X[n_train : n_train + n_val], Y[n_train : n_train + n_val]
    X_test, Y_test = X[n_train + n_val :], Y[n_train + n_val :]
    refs_train = refs_ok[:n_train]
    refs_val = refs_ok[n_train : n_train + n_val]
    refs_test = refs_ok[n_train + n_val :]

    # scaler: 只用训练集拟合
    y_mean, y_std = fit_price_scaler(Y_train)
    cfg = LstmDplus1Dplus4Config(**{**cfg.__dict__, "y_mean": y_mean, "y_std": y_std})

    # 标准化：输入价格（第0列）与标签
    def _scale_xy(Xb: np.ndarray, Yb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xb2 = Xb.copy()
        Xb2[:, :, 0] = transform_price(Xb2[:, :, 0], y_mean, y_std)
        Yb2 = transform_price(Yb, y_mean, y_std)
        return Xb2.astype(np.float32), Yb2.astype(np.float32)

    X_train_s, Y_train_s = _scale_xy(X_train, Y_train)
    X_val_s, Y_val_s = _scale_xy(X_val, Y_val) if len(X_val) else (X_val, Y_val)
    X_test_s, Y_test_s = _scale_xy(X_test, Y_test) if len(X_test) else (X_test, Y_test)

    # 每个样本的 future calendar 特征（96x7 flatten），只依赖 reference_date（未来可知）
    def _fut_flat(ref_list: List[pd.Timestamp]) -> np.ndarray:
        out = []
        for r in ref_list:
            _, fut = make_future_calendar_features(r, horizon_hours=cfg.horizon_hours, tz=None)
            out.append(fut.reshape(-1))
        return np.stack(out, axis=0).astype(np.float32) if out else np.empty((0, cfg.horizon_hours * 7), np.float32)

    F_train = _fut_flat(refs_train)
    F_val = _fut_flat(refs_val)
    F_test = _fut_flat(refs_test)

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(int(args.seed))

    device = args.device.strip().lower()
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))
    loss_fn = nn.SmoothL1Loss()

    def _loader(Xb: np.ndarray, Fb: np.ndarray, Yb: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(Xb),
            torch.from_numpy(Fb),
            torch.from_numpy(Yb),
        )
        return DataLoader(ds, batch_size=int(cfg.batch_size), shuffle=shuffle, drop_last=False)

    train_loader = _loader(X_train_s, F_train, Y_train_s, shuffle=True)
    val_loader = _loader(X_val_s, F_val, Y_val_s, shuffle=False) if len(X_val_s) else None

    best_val = float("inf")
    best_state = None

    for epoch in range(int(cfg.max_epochs)):
        model.train()
        tr_losses = []
        for xb, fb, yb in train_loader:
            xb = xb.to(device)
            fb = fb.to(device)
            yb = yb.to(device)
            pred = model(xb, fb)
            loss = loss_fn(pred, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.detach().cpu().item()))

        val_loss = np.nan
        if val_loader is not None:
            model.eval()
            vl = []
            with torch.no_grad():
                for xb, fb, yb in val_loader:
                    xb = xb.to(device)
                    fb = fb.to(device)
                    yb = yb.to(device)
                    pred = model(xb, fb)
                    loss = loss_fn(pred, yb)
                    vl.append(float(loss.detach().cpu().item()))
            val_loss = float(np.mean(vl)) if vl else np.nan

        train_loss = float(np.mean(tr_losses)) if tr_losses else np.nan
        print(f"epoch={epoch+1}/{cfg.max_epochs} train_loss={train_loss:.5f} val_loss={val_loss:.5f}")

        if val_loader is not None and np.isfinite(val_loss) and val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 简单测试集指标（在“反归一化”后算 MAPE/MAE/RMSE）
    from src.models.price_lstm_dplus1_4_hourly import inverse_transform_price

    metrics = {"n_train": int(len(X_train)), "n_val": int(len(X_val)), "n_test": int(len(X_test))}
    metrics_breakdown = {}
    if len(X_test_s):
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            xb = torch.from_numpy(X_test_s).to(device)
            fb = torch.from_numpy(F_test).to(device)
            pred_s = model(xb, fb).detach().cpu().numpy()
        pred = inverse_transform_price(pred_s, y_mean, y_std)
        true = Y_test
        # overall (all samples, all 96 hours)
        metrics.update(_reg_metrics(true.reshape(-1), pred.reshape(-1)))

        # breakdown by D+1..D+4 (each 24 hours)
        t4 = true.reshape(true.shape[0], 4, 24)
        p4 = pred.reshape(pred.shape[0], 4, 24)
        for di in range(4):
            k = f"D+{di+1}"
            metrics_breakdown[k] = _reg_metrics(t4[:, di, :].reshape(-1), p4[:, di, :].reshape(-1))

        # breakdown by hour-of-day within horizon (0..23 averaged across 4 days)
        th = t4.reshape(true.shape[0], 4, 24)
        ph = p4.reshape(pred.shape[0], 4, 24)
        hour_rows = []
        for h in range(24):
            hour_rows.append({"hour": int(h), **_reg_metrics(th[:, :, h].reshape(-1), ph[:, :, h].reshape(-1))})
        metrics_breakdown["by_hour"] = hour_rows

    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = project_root / out_root
    version_dir = out_root / "versions" / stamp
    current_dir = out_root / "current"

    save_artifacts(
        out_dir=version_dir,
        cfg=cfg,
        state_dict=best_state,
        extra={"metrics": metrics, "metrics_breakdown": metrics_breakdown, "data_path": str(data_path), "refs_ok": len(refs_ok)},
    )

    if current_dir.exists():
        shutil.rmtree(current_dir)
    shutil.copytree(version_dir, current_dir)

    (version_dir / "metrics.json").write_text(
        pd.Series(metrics).to_json(force_ascii=False, indent=2),
        encoding="utf-8",
    )
    (current_dir / "metrics.json").write_text(
        pd.Series(metrics).to_json(force_ascii=False, indent=2),
        encoding="utf-8",
    )
    # 额外输出更好用的汇总表
    metrics_dir = project_root / "outputs" / "metrics" / "price"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"scope": "overall", **metrics}]
    for k, v in (metrics_breakdown or {}).items():
        if k == "by_hour":
            continue
        rows.append({"scope": k, **v})
    summary_path = metrics_dir / f"price_lstm_dplus1_dplus4_hourly_metrics_{stamp}.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")

    if metrics_breakdown and "by_hour" in metrics_breakdown:
        by_hour_path = metrics_dir / f"price_lstm_dplus1_dplus4_hourly_metrics_by_hour_{stamp}.csv"
        pd.DataFrame(metrics_breakdown["by_hour"]).to_csv(by_hour_path, index=False, encoding="utf-8-sig")

    print(f"saved_version_dir={version_dir}")
    print(f"saved_current_dir={current_dir}")
    print(f"saved_metrics_summary={summary_path}")
    if metrics_breakdown and "by_hour" in metrics_breakdown:
        print(f"saved_metrics_by_hour={by_hour_path}")


if __name__ == "__main__":
    main()

