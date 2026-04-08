#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将项目内已训练好的短周期 stacked 模型复制到本交付包 models/current/。

默认源目录（见 manifest.json）：
  models/price_models/xgb_shortterm_hourly_cutoff_relative_stacked/current/

目标：
  price_shortterm_cutoff_relative_bundle/models/current
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    bundle_dir = project_root / "price_shortterm_cutoff_relative_bundle"
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    src_dir = project_root / manifest.get("default_source_models_dir", "models/price_models/xgb_shortterm_hourly_cutoff_relative_stacked/current")
    dst_dir = bundle_dir / "models" / "current"
    dst_dir.mkdir(parents=True, exist_ok=True)

    files = manifest.get("required_model_files", [])
    copied = []
    for fn in files:
        src = src_dir / fn
        if not src.exists():
            raise FileNotFoundError(f"找不到源文件：{src}")
        dst = dst_dir / fn
        shutil.copy2(src, dst)
        copied.append(str(dst))

    print("exported:")
    for p in copied:
        print(p)


if __name__ == "__main__":
    main()
