#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
向后兼容入口：与 price_da_vs_rt_bundle/train_da_vs_rt.py 一致（默认纯电价特征）。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
bundle_train = project_root / "price_da_vs_rt_bundle" / "train_da_vs_rt.py"

if __name__ == "__main__":
    cmd = [sys.executable, str(bundle_train)] + sys.argv[1:]
    raise SystemExit(subprocess.call(cmd, cwd=str(project_root)))
