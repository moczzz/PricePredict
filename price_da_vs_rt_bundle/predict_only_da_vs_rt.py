#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
仅预测：D+1~D+4 日前均价是否高于实时均价（二分类）。

输入二选一：
  --features  日度特征宽表 parquet（与训练列一致）
  --raw       日前/实时电价 xlsx/xls/csv（与训练同一套加载逻辑，自动特征工程后再取参考行）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import pandas as pd

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

BUNDLE_DIR = project_root / "price_da_vs_rt_bundle"
DEFAULT_MODEL_DIR = BUNDLE_DIR / "models" / "current"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict D+1~D+4 日前>实时 方向（LGB+XGB 分类）")
    p.add_argument(
        "--features",
        default="",
        help="日度特征 parquet；与 --raw 二选一",
    )
    p.add_argument(
        "--raw",
        default="",
        help="日前/实时电价 xlsx/csv（多 sheet 或宽表）；指定时忽略 --features",
    )
    p.add_argument(
        "--reference_date",
        default="",
        help="选用该日历日所在行（YYYY-MM-DD）；为空则取最后一行",
    )
    p.add_argument(
        "--model_dir",
        default="",
        help="模型目录；空则使用交付包 models/current",
    )
    p.add_argument(
        "--algo",
        choices=["lgb", "xgb", "both"],
        default="both",
        help="使用的算法",
    )
    p.add_argument("--out", default="", help="输出 CSV；空则写入交付包 predictions/")
    return p.parse_args()


def _load_meta(model_dir: Path) -> dict:
    p = model_dir / "meta.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _feature_cols_from_df(df: pd.DataFrame) -> List[str]:
    target_cols = [c for c in df.columns if c.startswith("y_日前高于实时")]
    exclude = {"date"} | set(target_cols)
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def main() -> None:
    args = _parse_args()

    if args.raw.strip():
        from src.data.price_data_loader import PriceDataLoader
        from src.da_vs_rt_price_only import build_features_table_price_only
        from src.utils.config import load_config

        feat_config = load_config(project_root / "configs" / "features" / "price_features_config.yaml")
        data_cfg = load_config(project_root / "configs" / "data" / "price_data_config.yaml")
        loader_cfg = data_cfg.get("loader", {})
        proc_cfg = data_cfg.get("processor", {})

        raw_path = Path(args.raw.strip())
        if not raw_path.is_absolute():
            raw_path = project_root / raw_path
        if not raw_path.exists():
            raise FileNotFoundError(f"原始电价文件不存在：{raw_path}")

        loader = PriceDataLoader(loader_cfg)
        market = loader.load_market_price_data(raw_path)
        # 推理只需特征，不要求 y_*（否则会丢掉最后几天，导致 reference_date 找不到）
        df = build_features_table_price_only(market, feat_config, proc_cfg)
    elif args.features.strip():
        feat_path = Path(args.features.strip())
        if not feat_path.is_absolute():
            feat_path = project_root / feat_path
        if not feat_path.exists():
            raise FileNotFoundError(f"特征文件不存在：{feat_path}")
        df = pd.read_parquet(feat_path)
    else:
        raise SystemExit("请指定 --features（parquet）或 --raw（xlsx/csv）")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    model_dir = Path(args.model_dir) if args.model_dir.strip() else DEFAULT_MODEL_DIR
    if not model_dir.is_absolute():
        model_dir = project_root / model_dir

    meta = _load_meta(model_dir)
    feature_cols = meta.get("feature_cols")
    if not feature_cols:
        feature_cols = _feature_cols_from_df(df)
    else:
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"特征表缺少 meta.json 中的列（前10个）：{missing[:10]}")

    if args.reference_date.strip():
        ref = pd.to_datetime(args.reference_date).normalize()
        sub = df[df["date"].dt.normalize() == ref]
        if sub.empty:
            dmin = str(df["date"].min())[:10] if "date" in df.columns and len(df) else ""
            dmax = str(df["date"].max())[:10] if "date" in df.columns and len(df) else ""
            raise RuntimeError(f"未找到 date={args.reference_date} 的行（可用范围 {dmin} ~ {dmax}）。")
        row = sub.iloc[[-1]]
    else:
        row = df.iloc[[-1]]

    X = row[feature_cols].fillna(0).astype(float)
    ref_out = row["date"].iloc[0] if "date" in row.columns else ""

    import lightgbm as lgb
    import xgboost as xgb

    horizons = ["D+1", "D+2", "D+3", "D+4"]
    rows_out = []

    for h in horizons:
        if args.algo in ("lgb", "both"):
            p_lgb = model_dir / f"price_da_vs_rt_{h}_lgb.txt"
            if not p_lgb.exists():
                raise FileNotFoundError(f"缺少模型：{p_lgb}")
            booster = lgb.Booster(model_file=str(p_lgb))
            prob = float(booster.predict(X)[0])
            cls = int(prob >= 0.5)
            rows_out.append(
                {
                    "reference_feature_date": str(ref_out)[:10],
                    "horizon": h,
                    "algo": "lgb",
                    "prob_日前高于实时": prob,
                    "pred_class": cls,
                    "label_meaning": "1=日前均价>实时均价, 0=否则",
                }
            )

        if args.algo in ("xgb", "both"):
            p_xgb = model_dir / f"price_da_vs_rt_{h}_xgb.json"
            if not p_xgb.exists():
                raise FileNotFoundError(f"缺少模型：{p_xgb}")
            clf = xgb.XGBClassifier()
            clf.load_model(str(p_xgb))
            prob_arr = clf.predict_proba(X)
            prob = float(prob_arr[0, 1]) if prob_arr.shape[1] > 1 else float(prob_arr[0, 0])
            cls = int(clf.predict(X)[0])
            rows_out.append(
                {
                    "reference_feature_date": str(ref_out)[:10],
                    "horizon": h,
                    "algo": "xgb",
                    "prob_日前高于实时": prob,
                    "pred_class": cls,
                    "label_meaning": "1=日前均价>实时均价, 0=否则",
                }
            )

    out_df = pd.DataFrame(rows_out)

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = project_root / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        pred_dir = BUNDLE_DIR / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        out_path = pred_dir / f"da_vs_rt_pred_{stamp}.csv"

    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(str(out_path))


if __name__ == "__main__":
    main()
