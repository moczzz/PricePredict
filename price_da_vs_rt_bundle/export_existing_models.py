#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""将项目 models/price_models/ 下已训练的日前vs实时方向模型复制到本交付包，并尽量生成 meta.json。"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "scripts" / "training"))

bundle_dir = project_root / "price_da_vs_rt_bundle"


def main() -> None:
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    src_root = project_root / manifest.get("default_source_models_dir", "models/price_models")
    dst = bundle_dir / "models" / "current"
    dst.mkdir(parents=True, exist_ok=True)

    for fn in manifest.get("model_files", []):
        s = src_root / fn
        if not s.exists():
            raise FileNotFoundError(f"缺少源模型：{s}")
        shutil.copy2(s, dst / fn)

    # 尝试从特征表生成 meta.json（特征列顺序与训练一致）
    try:
        from price_train_common import get_feature_and_target_columns

        data_rel = manifest.get(
            "default_features_table",
            "processed/features_engineered/price/prediction_table_da_vs_rt_price_only.parquet",
        )
        p = project_root / data_rel
        if p.exists():
            import pandas as pd

            df = pd.read_parquet(p)
            target_cols = [c for c in df.columns if c.startswith("y_日前高于实时")]
            feature_cols, _ = get_feature_and_target_columns(df, target_cols)
            meta = {
                "task": "da_vs_rt_direction",
                "target_cols": target_cols,
                "feature_cols": feature_cols,
                "n_features": len(feature_cols),
                "horizons": ["D+1", "D+2", "D+3", "D+4"],
                "label": "1=日前日均价>实时日均价, 0=否则",
                "source_table": str(data_rel),
            }
            (dst / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"written meta.json ({len(feature_cols)} features)")
    except Exception as e:
        print(f"meta.json 未自动生成（可训练后生成）：{e}")

    print("exported to", dst)


if __name__ == "__main__":
    main()
