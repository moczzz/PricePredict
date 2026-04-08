#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将项目现有长周期小时级模型导出到交付包目录下（便于打包给别人）。

默认源目录：
  models/price_models/longcycle_hourly/

默认目标目录：
  price_longcycle_hourly_bundle/models/current/
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    bundle_dir = project_root / "price_longcycle_hourly_bundle"
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    src_dir = project_root / manifest.get("default_models_dir", "models/price_models/longcycle_hourly")
    dst_dir = bundle_dir / "models" / "current"
    dst_dir.mkdir(parents=True, exist_ok=True)

    model_files = manifest["model_files"]
    copied = []
    for day_type, fname in model_files.items():
        src = src_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"找不到源模型文件：{src}")
        dst = dst_dir / fname
        shutil.copyfile(src, dst)
        copied.append(str(dst))

    print("exported:")
    for p in copied:
        print(p)


if __name__ == "__main__":
    main()

