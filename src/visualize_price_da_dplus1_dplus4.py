import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "绘制日前电价预测曲线（支持仅预测 or 真实值+预测）。"
            "典型列：datetime, price_da_pred, price_da_true(可选)。"
        )
    )
    p.add_argument(
        "--csv",
        required=True,
        help="预测/回测CSV路径（需包含 datetime 与 price_da_pred；可选 price_da_true）。",
    )
    p.add_argument(
        "--start",
        default="",
        help="起始时间，例如 2026-03-18 00:00:00；为空则默认取最后 --hours 小时窗口。",
    )
    p.add_argument(
        "--starts",
        default="",
        help="批量起始时间列表（用逗号分隔），例如：\"2025-11-15 00:00:00,2025-11-19 00:00:00\"。设置后会输出多张图。",
    )
    p.add_argument("--hours", type=int, default=96, help="绘图窗口长度（小时），默认 96（4天）。")
    p.add_argument(
        "--true_parquet",
        default="processed/price_data/price_cleaned.parquet",
        help="真实电价parquet路径（可选；用于对比）。默认：processed/price_data/price_cleaned.parquet",
    )
    p.add_argument(
        "--true_time_col",
        default="datetime",
        help="真实数据时间列名（默认 datetime）。",
    )
    p.add_argument(
        "--true_col",
        default="日前电价",
        help="真实数据电价列名（默认：日前电价）。",
    )
    p.add_argument(
        "--out",
        default="",
        help="输出PNG路径；为空则写入 outputs/visualizations/price/ 下并自动命名。",
    )
    p.add_argument(
        "--out_dir",
        default="",
        help="批量输出目录（可选）。设置 --starts 时优先使用；默认 outputs/visualizations/price/",
    )
    p.add_argument("--title", default="", help="图标题（可选）。")
    return p.parse_args()


def _pick_window(df: pd.DataFrame, start: str, hours: int) -> pd.DataFrame:
    if start:
        start_ts = pd.to_datetime(start)
        end_ts = start_ts + pd.Timedelta(hours=hours)
        out = df[(df["datetime"] >= start_ts) & (df["datetime"] < end_ts)].copy()
        return out

    # 默认取最后 hours 小时
    df_sorted = df.sort_values("datetime").copy()
    return df_sorted.tail(hours)


def _maybe_attach_true(
    df_pred: pd.DataFrame,
    true_parquet: str,
    true_time_col: str,
    true_col: str,
) -> pd.DataFrame:
    true_path = Path(true_parquet)
    if not true_path.exists():
        return df_pred

    # 兼容历史数据列名（有时会出现乱码列名）
    try_cols = [true_col, "日前电价", "��ǰ���", "day_ahead_price", "price_da_true"]
    df_all = pd.read_parquet(true_path)
    if true_time_col not in df_all.columns and "datetime" in df_all.columns:
        true_time_col = "datetime"

    picked = None
    for c in try_cols:
        if c in df_all.columns:
            picked = c
            break
    if picked is None or true_time_col not in df_all.columns:
        return df_pred

    df_true = df_all[[true_time_col, picked]].copy()
    df_true = df_true.rename(columns={true_time_col: "datetime", picked: "price_da_true"}).copy()
    df_true["datetime"] = pd.to_datetime(df_true["datetime"])
    df_true = df_true.dropna(subset=["datetime"]).drop_duplicates(subset=["datetime"])

    out = df_pred.merge(df_true, on="datetime", how="left")
    return out


def main() -> None:
    args = _parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到CSV：{csv_path}")

    df = pd.read_csv(csv_path)
    if "datetime" not in df.columns:
        raise ValueError("CSV缺少 datetime 列")
    if "price_da_pred" not in df.columns:
        raise ValueError("CSV缺少 price_da_pred 列")

    df["datetime"] = pd.to_datetime(df["datetime"])

    # 如果CSV本身没有真实值列，则尝试从parquet补充
    if "price_da_true" not in df.columns:
        df = _maybe_attach_true(df, args.true_parquet, args.true_time_col, args.true_col)

    # 兼容不同 matplotlib 版本的 style 命名（批量绘图时只设置一次）
    for style_name in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"):
        try:
            plt.style.use(style_name)
            break
        except OSError:
            continue

    starts = [s.strip() for s in str(args.starts).split(",") if s.strip()]
    if not starts:
        starts = [args.start] if args.start else [""]

    out_dir = Path(args.out_dir) if args.out_dir else (Path("outputs") / "visualizations" / "price")
    out_dir.mkdir(parents=True, exist_ok=True)

    rendered = 0
    for start in starts:
        df_win = _pick_window(df, start, args.hours)
        if df_win.empty:
            continue

        if args.out and len(starts) == 1:
            out_path = Path(args.out)
        else:
            start_s = df_win["datetime"].min().strftime("%Y%m%d_%H")
            end_s = df_win["datetime"].max().strftime("%Y%m%d_%H")
            out_path = out_dir / f"price_da_pred_{start_s}_to_{end_s}.png"

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(df_win["datetime"], df_win["price_da_pred"], label="Pred: price_da_pred", linewidth=2.0)
        if "price_da_true" in df_win.columns and df_win["price_da_true"].notna().any():
            ax.plot(
                df_win["datetime"],
                df_win["price_da_true"],
                label="True: price_da_true",
                linewidth=1.6,
                alpha=0.85,
            )

        ax.set_xlabel("Time")
        ax.set_ylabel("Price")
        if args.title:
            ax.set_title(args.title)
        else:
            ax.set_title(f"Day-ahead price prediction (window: {len(df_win)} hours)")

        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
        ax.legend(loc="best")
        fig.tight_layout()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160)
        plt.close(fig)

        print(str(out_path))
        rendered += 1

    if rendered == 0:
        raise ValueError("没有成功绘制任何窗口：可能 --starts/--start 不在数据范围内，或窗口为空。")


if __name__ == "__main__":
    main()

