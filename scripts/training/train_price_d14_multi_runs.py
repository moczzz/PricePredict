#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多轮训练 D+1~D+4 日前电价模型，选择指标最好的 seed 一组模型保留。

逻辑：
1. 依次用不同 seed 调用 train_price_d14.py（例如 42, 43, 44）。
2. 每轮训练后，将 metrics 与模型文件复制带 seed 后缀的备份。
3. 对每个 seed，读取其验证集指标 CSV，计算所有目标+模型的平均 MAPE。
4. 选择平均 MAPE 最小的 seed，将对应的模型与 metrics 恢复为“主文件名”（覆盖当前）。
"""
import shutil
import subprocess
from pathlib import Path

import pandas as pd


SEEDS = [42, 43, 44]


def run_one_seed(project_root: Path, seed: int):
    cmd = ["python", "scripts/training/train_price_d14.py", "--seed", str(seed)]
    print(f"\n=== Running train_price_d14.py with seed={seed} ===")
    subprocess.run(cmd, cwd=project_root, check=True)


def backup_files_for_seed(models_dir: Path, metrics_dir: Path, seed: int):
    # 备份指标
    for name in ["price_d14_val_metrics.csv", "price_d14_test_metrics.csv"]:
        src = metrics_dir / name
        if src.exists():
            dst = metrics_dir / f"{src.stem}_s{seed}{src.suffix}"
            shutil.copy2(src, dst)
            print("Backed up metrics:", dst)

    # 备份模型：所有 price_d14_D+*_*.txt/json
    for src in models_dir.glob("price_d14_D+*_*"):
        dst = models_dir / f"{src.stem}_s{seed}{src.suffix}"
        shutil.copy2(src, dst)
        print("Backed up model:", dst)


def select_best_seed(metrics_dir: Path) -> int:
    scores = {}
    for seed in SEEDS:
        path = metrics_dir / f"price_d14_val_metrics_s{seed}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        # 所有目标+模型的平均 MAPE 越低越好
        scores[seed] = df["MAPE"].mean()
    if not scores:
        raise RuntimeError("未找到任何带 seed 后缀的验证集指标文件。")
    best_seed = min(scores, key=scores.get)
    print("\n平均 MAPE（验证集）按 seed：", scores)
    print("选择最优 seed:", best_seed)
    return best_seed


def restore_best_seed_files(models_dir: Path, metrics_dir: Path, best_seed: int):
    # 恢复指标
    for name in ["price_d14_val_metrics.csv", "price_d14_test_metrics.csv"]:
        backup = metrics_dir / f"{Path(name).stem}_s{best_seed}{Path(name).suffix}"
        if backup.exists():
            shutil.copy2(backup, metrics_dir / name)
            print("Restored metrics from best seed:", backup, "->", name)

    # 恢复模型
    # 先删除现有主模型文件，避免混淆
    for src in models_dir.glob("price_d14_D+*_*"):
        if f"_s{best_seed}" in src.stem:
            continue
        # 只删不带 _s{seed} 后缀的主文件
        if "_s" not in src.stem:
            src.unlink(missing_ok=True)
    # 再从 best_seed 备份恢复
    for backup in models_dir.glob(f"price_d14_D+*_*_s{best_seed}*"):
        base_name = backup.name.replace(f"_s{best_seed}", "")
        dst = models_dir / base_name
        shutil.copy2(backup, dst)
        print("Restored model from best seed:", backup, "->", dst.name)


def main():
    project_root = Path(__file__).resolve().parent.parent.parent
    models_dir = project_root / "models" / "price_models"
    metrics_dir = project_root / "outputs" / "metrics" / "price"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        run_one_seed(project_root, seed)
        backup_files_for_seed(models_dir, metrics_dir, seed)

    best_seed = select_best_seed(metrics_dir)
    restore_best_seed_files(models_dir, metrics_dir, best_seed)
    print("\nDone. Best seed =", best_seed)


if __name__ == "__main__":
    main()

