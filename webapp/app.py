from __future__ import annotations

import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_LONG = PROJECT_ROOT / "price_longcycle_hourly_bundle"
PREDICT_SCRIPT_LONG = BUNDLE_LONG / "predict_only_longcycle_hourly.py"
TRAIN_SCRIPT_LONG = BUNDLE_LONG / "update_models_longcycle_hourly.py"

BUNDLE_SHORT = PROJECT_ROOT / "price_shortterm_cutoff_relative_bundle"
PREDICT_SCRIPT_SHORT = BUNDLE_SHORT / "predict_only_shortterm_cutoff_relative.py"
TRAIN_SCRIPT_SHORT = BUNDLE_SHORT / "train_shortterm_cutoff_relative_stacked.py"

BUNDLE_DIR = PROJECT_ROOT / "price_da_vs_rt_bundle"
PREDICT_SCRIPT_DIR = BUNDLE_DIR / "predict_only_da_vs_rt.py"
TRAIN_SCRIPT_DIR = BUNDLE_DIR / "train_da_vs_rt.py"

# 视觉主题（电力/数据类：深青 + 琥珀点缀）
_ACCENT = "#0d9488"
_ACCENT_MUTED = "#14b8a6"
_SURFACE = "#ffffff"
_BORDER = "#e2e8f0"
_TEXT = "#0f172a"
_TEXT_MUTED = "#64748b"


def _inject_theme_css() -> None:
    st.markdown(
        f"""
        <style>
        /* 主区宽度与留白 */
        .block-container {{
            padding-top: 1.25rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }}
        /* 标题区 */
        .lp-hero {{
            background: linear-gradient(135deg, #f0fdfa 0%, #ecfeff 45%, #f8fafc 100%);
            border: 1px solid {_BORDER};
            border-radius: 16px;
            padding: 1.5rem 1.75rem 1.35rem 1.75rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .lp-hero h1 {{
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {_TEXT};
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }}
        .lp-hero p {{
            margin: 0;
            color: {_TEXT_MUTED};
            font-size: 0.95rem;
            line-height: 1.55;
        }}
        .lp-badge {{
            display: inline-block;
            background: {_ACCENT};
            color: white;
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            padding: 0.2rem 0.55rem;
            border-radius: 6px;
            margin-bottom: 0.65rem;
            text-transform: uppercase;
        }}
        /* 分区小标题 */
        h3 {{
            font-size: 1.05rem !important;
            font-weight: 600 !important;
            color: {_TEXT} !important;
            margin-top: 0.25rem !important;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid #ccfbf1;
        }}
        /* Tabs 样式增强 */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: #f1f5f9;
            padding: 6px 8px;
            border-radius: 12px;
            border: 1px solid {_BORDER};
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px;
            padding: 0.5rem 1rem;
            font-weight: 500;
        }}
        .stTabs [aria-selected="true"] {{
            background: {_SURFACE} !important;
            color: {_ACCENT} !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
        }}
        /* 信息框圆角 */
        div[data-testid="stAlert"] {{
            border-radius: 12px;
        }}
        /* 下载按钮区域 */
        [data-testid="stDownloadButton"] button {{
            border-radius: 10px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _hero() -> None:
    st.markdown(
        f"""
        <div class="lp-hero">
            <div class="lp-badge">powerpredict · 电价</div>
            <h1>日前电价 · 预测工作台</h1>
            <p>长周期分日型 LightGBM；短周期 96h XGB+Ridge+Bias；方向性 D+1～D+4 日前 vs 实时（默认纯电价特征，支持 parquet / csv / 多 sheet xlsx）。支持上传、跳行解析与网页训练。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _plot_forecast(
    df_view: pd.DataFrame,
    *,
    color_by: str = "none",
    title: str = "预测电价曲线（元/MWh）",
) -> go.Figure:
    if "datetime" not in df_view.columns or "price_da_pred" not in df_view.columns:
        return go.Figure()
    color_col = None
    if color_by == "day_type" and "day_type" in df_view.columns:
        color_col = "day_type"
    elif color_by == "horizon_day" and "horizon_day" in df_view.columns:
        color_col = "horizon_day"

    if color_col:
        plot_df = df_view.copy()
        if color_col == "horizon_day":
            plot_df = plot_df.copy()
            plot_df["D+日"] = plot_df["horizon_day"].apply(lambda x: f"D+{int(x)}")
            color_col_plot = "D+日"
        else:
            color_col_plot = color_col
        fig = px.line(
            plot_df,
            x="datetime",
            y="price_da_pred",
            color=color_col_plot,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
    else:
        fig = px.line(df_view, x="datetime", y="price_da_pred")
        fig.update_traces(
            line=dict(color=_ACCENT, width=2),
            fillcolor="rgba(13, 148, 136, 0.08)",
            fill="tozeroy",
        )
    fig.update_layout(
        template="plotly_white",
        height=460,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#fafafa",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=12, color=_TEXT),
        title=dict(
            text=title,
            font=dict(size=15, color=_TEXT),
            x=0,
            xanchor="left",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.85)",
        ),
        xaxis=dict(showgrid=True, gridcolor="#e8e8e8", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="#e8e8e8", zeroline=False),
        hovermode="x unified",
    )
    return fig


def _detect_outliers_robust_zscore(x: pd.Series, *, z: float = 6.0) -> pd.Series:
    """
    Robust z-score based on MAD.
    Returns boolean mask where True indicates outlier.
    """
    v = pd.to_numeric(x, errors="coerce")
    med = v.median()
    mad = (v - med).abs().median()
    if mad is None or not np.isfinite(mad) or mad <= 0:
        return pd.Series(False, index=v.index)
    robust_z = 0.6745 * (v - med) / mad
    return robust_z.abs() > float(z)


def _auto_fix_outliers(
    df: pd.DataFrame,
    *,
    time_col: str,
    value_col: str,
    outlier_mask: pd.Series,
) -> pd.DataFrame:
    """
    Auto处理策略（保守）：异常点置为 NaN，然后按时间排序做线性插值，最后 bfill/ffill。
    """
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
    out = out.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)
    mask = outlier_mask.reindex(out.index).fillna(False).astype(bool)
    out.loc[mask, value_col] = np.nan
    out[value_col] = out[value_col].interpolate(method="linear").bfill().ffill()
    return out


def _render_outlier_panel(
    df: pd.DataFrame,
    *,
    time_col: str,
    value_col: str,
    panel_key: str,
) -> tuple[pd.DataFrame, bool]:
    """
    UI：异常值检测 + 可视化 + 是否自动处理。
    Returns: (possibly cleaned df, was_cleaned)
    """
    if time_col not in df.columns or value_col not in df.columns:
        st.warning("无法进行异常值检测：缺少时间列或数值列。")
        return df, False

    d = df[[time_col, value_col]].copy()
    d[time_col] = pd.to_datetime(d[time_col], errors="coerce")
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)
    if d.empty:
        st.warning("无法进行异常值检测：数据为空。")
        return df, False

    z_th = st.slider("异常阈值（Robust Z）", min_value=3.0, max_value=12.0, value=6.0, step=0.5, key=f"{panel_key}_z")
    out_mask = _detect_outliers_robust_zscore(d[value_col], z=float(z_th))
    n_out = int(out_mask.sum())
    st.caption(f"检测到异常点：{n_out} / {len(d)}（阈值={z_th}）")

    view = d.copy()
    view["is_outlier"] = out_mask.astype(int)

    fig = px.scatter(
        view,
        x=time_col,
        y=value_col,
        color=view["is_outlier"].map({0: "正常", 1: "异常"}),
        color_discrete_map={"正常": _ACCENT, "异常": "#ef4444"},
        title="异常值检测（散点，高亮异常点）",
    )
    fig.update_layout(template="plotly_white", height=340, margin=dict(l=12, r=12, t=48, b=12))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=f"{panel_key}_scatter")

    h1, h2 = st.columns([1, 1], gap="medium")
    with h1:
        fig_h = px.histogram(view, x=value_col, color=view["is_outlier"].map({0: "正常", 1: "异常"}), nbins=60)
        fig_h.update_layout(template="plotly_white", height=260, margin=dict(l=12, r=12, t=30, b=12), title="分布（含异常点）")
        st.plotly_chart(fig_h, use_container_width=True, config={"displayModeBar": False}, key=f"{panel_key}_hist")
    with h2:
        st.markdown("###### 异常点预览（前 50 条）")
        st.dataframe(view.loc[view["is_outlier"] == 1].head(50), use_container_width=True, hide_index=True, height=260)

    do_fix = st.toggle("自动处理异常值（置空+插值）", value=False, key=f"{panel_key}_autofix")
    if not do_fix:
        return df, False

    fixed = _auto_fix_outliers(d, time_col=time_col, value_col=value_col, outlier_mask=out_mask)
    st.success("已生成自动处理后的数据（将用于后续预测/训练）。")
    return fixed, True

def _plot_direction_bars(df: pd.DataFrame) -> go.Figure:
    """方向性预测结果：按 horizon × algo 的柱状图（概率）。"""
    prob_candidates = [c for c in df.columns if "prob" in c.lower() or "日前高于" in c]
    prob_col = prob_candidates[0] if prob_candidates else None
    if not prob_col or "horizon" not in df.columns or "algo" not in df.columns:
        return go.Figure()
    fig = px.bar(
        df,
        x="horizon",
        y=prob_col,
        color="algo",
        barmode="group",
        color_discrete_map={"lgb": _ACCENT, "xgb": "#6366f1"},
    )
    fig.update_layout(
        template="plotly_white",
        height=420,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#fafafa",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=12, color=_TEXT),
        title=dict(
            text="P(日前日均价 > 实时日均价)",
            font=dict(size=15, color=_TEXT),
            x=0,
            xanchor="left",
        ),
        yaxis=dict(range=[0, 1], title="概率"),
        xaxis=dict(title="预测 horizon"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _run_predict_direction(
    *,
    features_path: Optional[Path] = None,
    raw_path: Optional[Path] = None,
    reference_date_str: str = "",
    model_dir: Optional[Path] = None,
    algo: str = "both",
    out_csv: Optional[Path] = None,
) -> Path:
    if not PREDICT_SCRIPT_DIR.exists():
        raise FileNotFoundError(f"找不到脚本：{PREDICT_SCRIPT_DIR}")
    if raw_path is not None:
        if not raw_path.exists():
            raise FileNotFoundError(f"找不到电价文件：{raw_path}")
    elif features_path is not None:
        if not features_path.exists():
            raise FileNotFoundError(f"找不到特征文件：{features_path}")
    else:
        raise ValueError("需指定 features_path 或 raw_path")

    cmd = [sys.executable, str(PREDICT_SCRIPT_DIR), "--algo", algo]
    if raw_path is not None:
        cmd += ["--raw", str(raw_path)]
    else:
        cmd += ["--features", str(features_path)]
    if reference_date_str.strip():
        cmd += ["--reference_date", reference_date_str.strip()]
    if model_dir is not None:
        cmd += ["--model_dir", str(model_dir)]
    if out_csv is not None:
        cmd += ["--out", str(out_csv)]

    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy(),
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"方向性预测失败（exit={proc.returncode}）。\n{msg}")

    printed = (proc.stdout or "").strip().splitlines()[-1].strip() if (proc.stdout or "").strip() else ""
    if out_csv is not None:
        out_path = out_csv
    elif printed:
        out_path = Path(printed)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
    else:
        raise RuntimeError("脚本未返回输出路径。")

    if not out_path.exists():
        raise RuntimeError(f"输出不存在：{out_path}")
    return out_path


def _ensure_dirs() -> Tuple[Path, Path]:
    cache_dir = PROJECT_ROOT / "webapp" / ".cache"
    uploads_dir = cache_dir / "uploads"
    runs_dir = cache_dir / "runs"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    return uploads_dir, runs_dir


def _save_upload_to_disk(upload, uploads_dir: Path) -> Path:
    name = upload.name
    safe_name = "".join(c for c in name if c.isalnum() or c in ("-", "_", ".", " ")).strip().replace(" ", "_")
    if not safe_name:
        safe_name = "history.csv"
    out_path = uploads_dir / safe_name
    out_path.write_bytes(upload.getbuffer())
    return out_path


@st.cache_data(show_spinner=False)
def _xlsx_sheet_names(xlsx_path: str) -> list[str]:
    xls = pd.ExcelFile(xlsx_path)
    return list(xls.sheet_names)


@st.cache_data(show_spinner=False)
def _xlsx_preview_with_skip(xlsx_path: str, sheet_name: str, skiprows: int, nrows: int = 200) -> pd.DataFrame:
    return pd.read_excel(
        xlsx_path,
        sheet_name=sheet_name,
        skiprows=int(skiprows),
        header=0,
        nrows=nrows,
        engine="openpyxl",
    )


@st.cache_data(show_spinner=False)
def _csv_preview_with_skip(csv_path: str, skiprows: int, nrows: int = 200) -> pd.DataFrame:
    return pd.read_csv(csv_path, skiprows=int(skiprows), header=0, nrows=nrows)


@st.cache_data(show_spinner=False)
def _xlsx_preview_strict(xlsx_path: str, sheet_name: str, nrows: int = 200) -> pd.DataFrame:
    """严格模板预览：从第7行开始数据，前两列为时间与电价。"""
    df = pd.read_excel(
        xlsx_path,
        sheet_name=sheet_name,
        header=None,
        skiprows=6,
        nrows=nrows,
        usecols=[0, 1],
        engine="openpyxl",
    )
    df.columns = ["datetime", "price"]
    return df


@st.cache_data(show_spinner=False)
def _csv_preview_strict(csv_path: str, nrows: int = 200) -> pd.DataFrame:
    """严格模板预览：从第7行开始数据，前两列为时间与电价。"""
    df = pd.read_csv(csv_path, header=None, skiprows=6, nrows=nrows, usecols=[0, 1])
    df.columns = ["datetime", "price"]
    return df


def _materialize_history_file(
    raw_path: Path,
    uploads_dir: Path,
    *,
    xlsx_sheet: Optional[str] = None,
    skiprows: int = 0,
) -> Path:
    suf = raw_path.suffix.lower()
    if suf == ".parquet":
        return raw_path

    if suf == ".csv":
        if int(skiprows) <= 0:
            return raw_path
        df = pd.read_csv(raw_path, skiprows=int(skiprows), header=0)
        out_csv = uploads_dir / f"{raw_path.stem}__skip{int(skiprows)}.csv"
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        return out_csv

    if suf not in [".xlsx", ".xlsm", ".xls"]:
        raise ValueError(f"不支持的文件格式：{raw_path.name}")

    sheet = xlsx_sheet or "Sheet1"
    df = pd.read_excel(raw_path, sheet_name=sheet, skiprows=int(skiprows), header=0, engine="openpyxl")

    out_csv = uploads_dir / f"{raw_path.stem}__{sheet}__skip{int(skiprows)}.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_csv


def _materialize_history_file_strict(raw_path: Path, uploads_dir: Path, *, xlsx_sheet: Optional[str] = None) -> Path:
    """严格模板：从第 7 行开始为数据，第 1 列=时间，第 2 列=电价；输出为标准 CSV（datetime, price_da_true）。"""
    suf = raw_path.suffix.lower()
    if suf == ".parquet":
        return raw_path

    if suf in [".xlsx", ".xls", ".xlsm"]:
        sheet = xlsx_sheet or 0
        df = pd.read_excel(
            raw_path,
            sheet_name=sheet,
            header=None,
            skiprows=6,
            usecols=[0, 1],
            engine="openpyxl",
        )
        df.columns = ["datetime", "price_da_true"]
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df["price_da_true"] = pd.to_numeric(df["price_da_true"], errors="coerce")
        df = df.dropna(subset=["datetime", "price_da_true"])
        safe_sheet = str(sheet).replace(" ", "_").replace("/", "_")
        out_csv = uploads_dir / f"{raw_path.stem}__{safe_sheet}__strict.csv"
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        return out_csv

    if suf == ".csv":
        # 默认也按“第7行开始数据、前两列”为严格格式；若不符合再降级尝试 header=0
        try:
            df = pd.read_csv(raw_path, header=None, skiprows=6, usecols=[0, 1])
            df.columns = ["datetime", "price_da_true"]
        except Exception:
            df = pd.read_csv(raw_path, header=0)
            df = df.iloc[:, :2].copy()
            df.columns = ["datetime", "price_da_true"]
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df["price_da_true"] = pd.to_numeric(df["price_da_true"], errors="coerce")
        df = df.dropna(subset=["datetime", "price_da_true"])
        out_csv = uploads_dir / f"{raw_path.stem}__strict.csv"
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        return out_csv

    raise ValueError(f"不支持的文件格式：{raw_path.name}")


def _run_predict_only_long(
    history_path: Path,
    horizon_months: int,
    start_date: Optional[date],
    models_dir: Optional[Path],
    out_csv: Optional[Path],
) -> Path:
    if not PREDICT_SCRIPT_LONG.exists():
        raise FileNotFoundError(f"找不到预测脚本：{PREDICT_SCRIPT_LONG}")
    if not history_path.exists():
        raise FileNotFoundError(f"找不到历史数据：{history_path}")

    cmd = [
        sys.executable,
        str(PREDICT_SCRIPT_LONG),
        "--history",
        str(history_path),
        "--horizon_months",
        str(int(horizon_months)),
    ]

    if start_date is not None:
        cmd += ["--start", start_date.strftime("%Y-%m-%d")]
    if models_dir is not None:
        cmd += ["--models_dir", str(models_dir)]
    if out_csv is not None:
        cmd += ["--out", str(out_csv)]

    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy(),
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"预测失败（exit={proc.returncode}）。\n{msg}")

    printed = (proc.stdout or "").strip().splitlines()[-1].strip() if (proc.stdout or "").strip() else ""
    if out_csv is not None:
        out_path = out_csv
    elif printed:
        out_path = Path(printed)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
    else:
        raise RuntimeError("预测脚本未返回输出文件路径（stdout为空）。")

    if not out_path.exists():
        raise RuntimeError(f"预测输出不存在：{out_path}")
    return out_path


def _run_predict_only_short(
    history_path: Path,
    reference_date: date,
    model_dir: Optional[Path],
    out_csv: Optional[Path],
) -> Path:
    if not PREDICT_SCRIPT_SHORT.exists():
        raise FileNotFoundError(f"找不到预测脚本：{PREDICT_SCRIPT_SHORT}")
    if not history_path.exists():
        raise FileNotFoundError(f"找不到历史数据：{history_path}")

    cmd = [
        sys.executable,
        str(PREDICT_SCRIPT_SHORT),
        "--history",
        str(history_path),
        "--reference_date",
        reference_date.strftime("%Y-%m-%d"),
    ]
    if model_dir is not None:
        cmd += ["--model_dir", str(model_dir)]
    if out_csv is not None:
        cmd += ["--out", str(out_csv)]

    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy(),
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"预测失败（exit={proc.returncode}）。\n{msg}")

    printed = (proc.stdout or "").strip().splitlines()[-1].strip() if (proc.stdout or "").strip() else ""
    if out_csv is not None:
        out_path = out_csv
    elif printed:
        out_path = Path(printed)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
    else:
        raise RuntimeError("预测脚本未返回输出文件路径（stdout为空）。")

    if not out_path.exists():
        raise RuntimeError(f"预测输出不存在：{out_path}")
    return out_path


def _short_add_horizon_day(df: pd.DataFrame) -> pd.DataFrame:
    """从 reference_date 推导 D+1~D+4 的 horizon_day（1~4），供图表按日分段着色。"""
    out = df.copy()
    if "reference_date" not in out.columns or "datetime" not in out.columns:
        return out
    ref = pd.to_datetime(out["reference_date"].iloc[0]).normalize()
    horizon_start = ref + pd.Timedelta(days=1)
    dt = pd.to_datetime(out["datetime"])
    out["horizon_day"] = ((dt - horizon_start).dt.total_seconds() / 86400.0).astype(int) + 1
    out["horizon_day"] = out["horizon_day"].clip(1, 4)
    return out


def _read_preds(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def _mape(y_true: pd.Series, y_pred: pd.Series) -> float:
    yt = pd.to_numeric(y_true, errors="coerce")
    yp = pd.to_numeric(y_pred, errors="coerce")
    m = ~(yt.isna() | yp.isna()) & (yt.abs() >= 1.0)
    yt, yp = yt[m], yp[m]
    if len(yt) == 0:
        return float("nan")
    denom = yt.abs()
    return float((((yt - yp).abs() / denom).mean()) * 100.0)


def _latest_file(glob_pat: str, base: Path) -> Optional[Path]:
    files = sorted(base.glob(glob_pat))
    return files[-1] if files else None


def _plot_pred_vs_true(df: pd.DataFrame, *, title: str) -> go.Figure:
    if "datetime" not in df.columns:
        return go.Figure()
    d = df.copy()
    d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
    d = d.dropna(subset=["datetime"]).sort_values("datetime")

    fig = go.Figure()
    if "price_da_true" in d.columns and d["price_da_true"].notna().any():
        fig.add_trace(go.Scatter(x=d["datetime"], y=d["price_da_true"], name="真实", mode="lines", line=dict(color="#64748b", width=2)))
    if "price_da_pred" in d.columns and d["price_da_pred"].notna().any():
        fig.add_trace(go.Scatter(x=d["datetime"], y=d["price_da_pred"], name="预测", mode="lines", line=dict(color=_ACCENT, width=2)))
    fig.update_layout(
        template="plotly_white",
        height=420,
        margin=dict(l=12, r=12, t=48, b=12),
        title=dict(text=title, x=0, xanchor="left"),
        hovermode="x unified",
        plot_bgcolor="#fafafa",
    )
    return fig


def _plot_abs_error(df: pd.DataFrame, *, title: str) -> go.Figure:
    if "datetime" not in df.columns or "price_da_pred" not in df.columns or "price_da_true" not in df.columns:
        return go.Figure()
    d = df.copy()
    d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
    d["price_da_pred"] = pd.to_numeric(d["price_da_pred"], errors="coerce")
    d["price_da_true"] = pd.to_numeric(d["price_da_true"], errors="coerce")
    d = d.dropna(subset=["datetime", "price_da_pred", "price_da_true"]).sort_values("datetime")
    if d.empty:
        return go.Figure()
    d["abs_err"] = (d["price_da_pred"] - d["price_da_true"]).abs()
    fig = px.line(d, x="datetime", y="abs_err")
    fig.update_traces(line=dict(color="#f59e0b", width=2))
    fig.update_layout(template="plotly_white", height=260, margin=dict(l=12, r=12, t=40, b=12), title=title, plot_bgcolor="#fafafa")
    return fig

def _preview_table(path: Path, nrows: int = 200) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(path).head(nrows)
    return pd.read_csv(path, nrows=nrows)


def _guess_time_col(cols: list[str]) -> str:
    # 保留但不再在 UI/流程中使用（严格模板下固定为 datetime）
    for c in ["datetime", "date_time", "timestamp", "time", "日期时间", "时间", "日期"]:
        if c in cols:
            return c
    return ""


# --- 页面入口 ---
st.set_page_config(
    page_title="电价预测 · powerpredict",
    layout="wide",
    initial_sidebar_state="expanded",
)
_inject_theme_css()
_hero()

uploads_dir, runs_dir = _ensure_dirs()

with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 0.25rem 0 1rem 0;">
            <div style="font-weight:700;font-size:1.05rem;color:{_TEXT};letter-spacing:-0.02em;">powerpredict</div>
            <div style="font-size:0.8rem;color:{_TEXT_MUTED};margin-top:2px;">电力市场 · 日前电价</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**当前能力**")
    st.markdown(
        f'<p style="font-size:0.88rem;color:{_TEXT_MUTED};line-height:1.5;margin:0;">'
        "长周期 · 短周期 96h · 日前vs实时方向 · 网页训练</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("长周期模型（默认）")
    st.code("price_longcycle_hourly_bundle/models/current/", language=None)
    st.caption("短周期模型（默认）")
    st.code("price_shortterm_cutoff_relative_bundle/models/current/", language=None)
    st.caption("方向性模型（默认）")
    st.code("price_da_vs_rt_bundle/models/current/", language=None)

tab_dashboard, tab_predict_long, tab_predict_short, tab_predict_dir, tab_train = st.tabs(
    ["仪表盘", "长期预测", "短周期 D+1~D+4", "方向性 日前vs实时", "模型训练"]
)

with tab_dashboard:
    st.markdown("##### 模型表现仪表盘")
    st.caption("汇总当前模型的训练/验证指标，并提供 2025 全年预测 vs 真实对比图。")

    dash_dir = PROJECT_ROOT / "outputs" / "dashboard_2025"
    p_sum = dash_dir / "dashboard_summary_2025.csv"
    p_long = dash_dir / "longcycle_2025_hourly.csv"
    p_short = dash_dir / "shortterm_2025_hourly.csv"
    p_dir = dash_dir / "direction_2025_daily.csv"

    if not dash_dir.exists() or not p_sum.exists():
        st.warning("尚未生成 2025 仪表盘数据。请先运行：`python scripts/analysis/build_dashboard_2025.py`。")
        st.stop()

    # --- 误差（优先使用训练时保存的指标） ---
    # longcycle：metrics_history.csv（4日型 MAPE）
    long_metrics_path = PROJECT_ROOT / "price_longcycle_hourly_bundle" / "metrics" / "metrics_history.csv"
    long_mape = float("nan")
    long_by_daytype: dict[str, float] = {}
    if long_metrics_path.exists():
        try:
            mh = pd.read_csv(long_metrics_path)
            if not mh.empty:
                last = mh.iloc[-1]
                for k in ["workday", "saturday", "sunday", "holiday"]:
                    c = f"{k}_MAPE"
                    if c in mh.columns and pd.notna(last[c]):
                        long_by_daytype[k] = float(last[c])
                if long_by_daytype:
                    long_mape = float(np.mean(list(long_by_daytype.values())))
        except Exception:
            pass

    # shortterm：读取训练时保存的 D+1~D+4 指标（outputs/metrics/price 下 *_metrics_*.csv）
    short_mape = float("nan")
    short_mape_mean_d = float("nan")
    short_by_d: dict[str, float] = {}
    short_metrics_dir = PROJECT_ROOT / "outputs" / "metrics" / "price"
    short_metrics_path = None
    if short_metrics_dir.exists():
        cands = sorted(short_metrics_dir.glob("xgb_shortterm_hourly_cutoff_relative_*_metrics_*.csv"))
        short_metrics_path = cands[-1] if cands else None
    if short_metrics_path is not None and short_metrics_path.exists():
        try:
            sm = pd.read_csv(short_metrics_path)
            # 优先取 val_stacked_stage2_bias12；没有则取 val_stacked_stage2；再没有取 overall
            def pick_block(model_name: str) -> pd.DataFrame:
                if "model" not in sm.columns:
                    return pd.DataFrame()
                return sm[sm["model"] == model_name].copy()

            block = pick_block("val_stacked_stage2_bias12")
            if block.empty:
                block = pick_block("val_stacked_stage2")
            if block.empty:
                block = pick_block("stacked_stage2_bias12")
            if block.empty:
                block = pick_block("stacked_stage2")

            if not block.empty and {"scope", "MAPE"}.issubset(block.columns):
                for d in ["D+1", "D+2", "D+3", "D+4"]:
                    row = block[block["scope"] == d]
                    if not row.empty and pd.notna(row["MAPE"].iloc[0]):
                        short_by_d[d] = float(row["MAPE"].iloc[0])
                if "overall" in block["scope"].values:
                    short_mape = float(block[block["scope"] == "overall"]["MAPE"].iloc[0])
                if short_by_d:
                    short_mape_mean_d = float(np.mean(list(short_by_d.values())))
                    if not np.isfinite(short_mape):
                        short_mape = short_mape_mean_d
        except Exception:
            pass

    # direction：val/test accuracy/f1（训练输出）
    dir_metrics_val = PROJECT_ROOT / "price_da_vs_rt_bundle" / "metrics" / "price_da_vs_rt_val_metrics.csv"
    dir_metrics_test = PROJECT_ROOT / "price_da_vs_rt_bundle" / "metrics" / "price_da_vs_rt_test_metrics.csv"
    dir_acc = float("nan")
    dir_f1 = float("nan")
    if dir_metrics_test.exists():
        try:
            dm = pd.read_csv(dir_metrics_test)
            if not dm.empty and {"accuracy", "f1"}.issubset(dm.columns):
                sub = dm[dm["model"] == "xgb"] if "model" in dm.columns and (dm["model"] == "xgb").any() else dm
                dir_acc = float(sub["accuracy"].mean())
                dir_f1 = float(sub["f1"].mean())
        except Exception:
            pass

    dir_f1 = float("nan")

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.metric("长周期 MAPE（训练/验证）", f"{long_mape:.2f}%" if np.isfinite(long_mape) else "—")
        if long_by_daytype:
            st.caption(
                " / ".join([f"{k}={v:.2f}%" for k, v in long_by_daytype.items()])
            )
        else:
            st.caption("来源：`price_longcycle_hourly_bundle/metrics/metrics_history.csv`")
    with c2:
        st.metric("短周期 MAPE（overall）", f"{short_mape:.2f}%" if np.isfinite(short_mape) else "—")
        if np.isfinite(short_mape_mean_d):
            st.caption(f"D+1~D+4 简单均值：{short_mape_mean_d:.2f}%")
        if short_by_d:
            st.caption(" / ".join([f"{k}={v:.2f}%" for k, v in short_by_d.items()]))
        elif short_metrics_path is not None:
            st.caption(f"来源：`{short_metrics_path.relative_to(PROJECT_ROOT)}`")
        else:
            st.caption("来源：`outputs/metrics/price/xgb_shortterm_hourly_cutoff_relative_*_metrics_*.csv`（未找到）")
    with c3:
        st.metric("方向性（test 平均）Accuracy", f"{dir_acc:.3f}" if np.isfinite(dir_acc) else "—")
        st.caption(f"F1：{dir_f1:.3f}" if np.isfinite(dir_f1) else "—")
        if dir_metrics_test.exists():
            st.caption("来源：`price_da_vs_rt_bundle/metrics/price_da_vs_rt_test_metrics.csv`")

    st.markdown("---")
    st.markdown("##### 预测 vs 真实（可视化）")
    try:
        df_l = pd.read_csv(p_long)
        st.plotly_chart(_plot_pred_vs_true(df_l, title="长周期 · 2025 预测 vs 真实（小时级）"), use_container_width=True, key="dash_long_pvt")
        st.plotly_chart(_plot_abs_error(df_l, title="长周期 · 2025 绝对误差"), use_container_width=True, key="dash_long_abs")
    except Exception as e:
        st.warning(f"长周期对比图加载失败：{e}")

    try:
        df_s = pd.read_csv(p_short)
        st.plotly_chart(_plot_pred_vs_true(df_s, title="短周期 · 2025 预测 vs 真实（小时级）"), use_container_width=True, key="dash_short_pvt")
        st.plotly_chart(_plot_abs_error(df_s, title="短周期 · 2025 绝对误差"), use_container_width=True, key="dash_short_abs")
    except Exception as e:
        st.warning(f"短周期对比图加载失败：{e}")

with tab_predict_long:
    st.markdown("##### 数据与参数")
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown("###### ① 历史数据")
        upload = st.file_uploader(
            "拖拽或选择文件",
            type=["csv", "parquet", "xlsx", "xls", "xlsm"],
            help="支持 CSV / Parquet / Excel；严格模板：从第7行开始数据，第1列时间，第2列电价。",
            label_visibility="collapsed",
        )
        history_path_text = st.text_input(
            "或填写服务器上的数据路径",
            value="",
            placeholder="例如：processed/price_data/price_cleaned.parquet",
        )

        st.caption("解析规则：从第7行开始数据；第1列=时间；第2列=电价。无需选择 sheet/跳行/列名。")
        xlsx_sheet = None
        if upload is not None and Path(upload.name).suffix.lower() in [".xlsx", ".xlsm", ".xls"]:
            with st.expander("选择工作表与预览", expanded=True):
                tmp_path = _save_upload_to_disk(upload, uploads_dir)
                sheets = _xlsx_sheet_names(str(tmp_path))
                xlsx_sheet = st.selectbox("工作表", options=sheets, index=0, key="lp_long_sheet")
                try:
                    preview = _xlsx_preview_strict(str(tmp_path), xlsx_sheet, nrows=200)
                    st.dataframe(preview.head(40), use_container_width=True, hide_index=True, height=220)
                except Exception as e:
                    st.warning(f"预览失败：{e}")
        elif upload is not None and Path(upload.name).suffix.lower() == ".csv":
            with st.expander("预览（严格模板）", expanded=False):
                tmp_path = _save_upload_to_disk(upload, uploads_dir)
                try:
                    preview = _csv_preview_strict(str(tmp_path), nrows=200)
                    st.dataframe(preview.head(40), use_container_width=True, hide_index=True, height=220)
                except Exception as e:
                    st.warning(f"预览失败：{e}")

    with c2:
        st.markdown("###### ② 预测参数")
        horizon_months = st.selectbox("预测跨度（月）", [1, 2, 3], index=2)
        use_custom_start = st.toggle("自定义预测起点", value=False)
        start_date = st.date_input("起点日期", value=date.today(), disabled=not use_custom_start)
        models_dir_text = st.text_input(
            "自定义模型目录（可选）",
            value="",
            placeholder="默认：price_longcycle_hourly_bundle/models/current",
        )

    st.markdown("---")
    r1, r2 = st.columns([1, 2], gap="medium")
    with r1:
        run = st.button("开始预测", type="primary", use_container_width=True)
    with r2:
        st.info("首次使用请确认 `models/current/` 下已有 4 个 `*.txt` 日型模型。")

    if run:
        with st.spinner("正在计算预测，请稍候…"):
            raw_path: Optional[Path] = None
            if upload is not None:
                raw_path = _save_upload_to_disk(upload, uploads_dir)
            elif history_path_text.strip():
                p = Path(history_path_text.strip())
                raw_path = p if p.is_absolute() else (PROJECT_ROOT / p)

            if raw_path is None:
                st.error("请上传文件或填写数据路径。")
                st.stop()

            history_path = _materialize_history_file_strict(raw_path, uploads_dir, xlsx_sheet=xlsx_sheet)
            # 异常值检测与可选自动处理（对 price_da_true）
            try:
                df_hist = pd.read_csv(history_path)
                with st.expander("数据预处理：异常值检测", expanded=False):
                    df_fixed, was_fixed = _render_outlier_panel(
                        df_hist,
                        time_col="datetime",
                        value_col="price_da_true",
                        panel_key="pp_long_pre",
                    )
                if was_fixed:
                    cleaned_path = uploads_dir / f"{history_path.stem}__cleaned.csv"
                    df_fixed.to_csv(cleaned_path, index=False, encoding="utf-8-sig")
                    history_path = cleaned_path
            except Exception as e:
                st.warning(f"异常值检测跳过：{e}")

            models_dir: Optional[Path] = None
            if models_dir_text.strip():
                p = Path(models_dir_text.strip())
                models_dir = p if p.is_absolute() else (PROJECT_ROOT / p)

            out_csv = runs_dir / f"longcycle_pred_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"

            out_path = _run_predict_only_long(
                history_path=history_path,
                horizon_months=int(horizon_months),
                start_date=(start_date if use_custom_start else None),
                models_dir=models_dir,
                out_csv=out_csv,
            )

            df = _read_preds(out_path)

        st.success("预测已完成")
        if df.empty:
            st.warning("结果为空，请检查历史长度与列名。")
            st.stop()

        m1, m2, m3, m4 = st.columns(4)
        preds = df["price_da_pred"] if "price_da_pred" in df.columns else pd.Series(dtype=float)
        with m1:
            st.metric("预测点数", f"{len(df):,}")
        with m2:
            st.metric("均价", f"{preds.mean():.2f}" if len(preds) else "—", help="元/MWh")
        with m3:
            st.metric("最高", f"{preds.max():.2f}" if len(preds) else "—")
        with m4:
            st.metric("最低", f"{preds.min():.2f}" if len(preds) else "—")

        st.caption(f"输出文件：`{out_path.name}`")

        st.markdown("##### 结果图表")
        f1, f2, f3 = st.columns([1, 1, 1], gap="medium")
        with f1:
            date_range = None
            if "date" in df.columns:
                date_min = pd.to_datetime(df["date"]).min().date()
                date_max = pd.to_datetime(df["date"]).max().date()
                date_range = st.date_input("日期范围", value=(date_min, date_max))
        with f2:
            day_type_sel = None
            if "day_type" in df.columns:
                day_types = sorted([x for x in df["day_type"].dropna().unique().tolist()])
                day_type_sel = st.multiselect("日型", options=day_types, default=day_types)
        with f3:
            color_by_daytype = st.toggle("按日型分段着色", value=False, help="核对工作日/周末/节假日所用模型")
            st.download_button(
                "下载 CSV",
                data=out_path.read_bytes(),
                file_name=out_path.name,
                mime="text/csv",
                use_container_width=True,
            )

        df_view = df.copy()
        if date_range and isinstance(date_range, tuple) and len(date_range) == 2:
            d0, d1 = date_range
            if "datetime" in df_view.columns:
                df_view = df_view[
                    (df_view["datetime"] >= pd.Timestamp(d0))
                    & (df_view["datetime"] < pd.Timestamp(d1) + pd.Timedelta(days=1))
                ]
        if day_type_sel is not None and "day_type" in df_view.columns:
            df_view = df_view[df_view["day_type"].isin(day_type_sel)]

        if "datetime" in df_view.columns and "price_da_pred" in df_view.columns:
            fig = _plot_forecast(
                df_view,
                color_by="day_type" if color_by_daytype else "none",
                title="长周期 · 预测电价（元/MWh）",
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True}, key="long_forecast")
        else:
            st.warning("缺少绘图所需列。")

        st.markdown("##### 明细（前 200 行）")
        st.dataframe(df_view.head(200), use_container_width=True, hide_index=True, height=360)

with tab_predict_short:
    st.markdown("##### 数据与参数")
    st.caption("给定参考日 D，预测 **D+1 日 0 点起连续 96 小时**（D+1～D+4）日前电价；数据截止与 `meta.json` 中 D−6 12:00 规则一致。")

    s1, s2 = st.columns([1, 1], gap="large")
    with s1:
        st.markdown("###### ① 历史数据")
        upload_s = st.file_uploader(
            "拖拽或选择文件",
            type=["csv", "parquet", "xlsx", "xls", "xlsm"],
            help="需覆盖 cutoff 及滞后所需整点；支持 Excel 跳行。",
            label_visibility="collapsed",
            key="short_upload",
        )
        history_path_text_s = st.text_input(
            "或填写服务器上的数据路径",
            value="",
            placeholder="例如：processed/price_data/price_cleaned.parquet",
            key="short_hist_path",
        )
        st.caption("解析规则：从第7行开始数据；第1列=时间；第2列=电价。无需选择 sheet/跳行/列名。")
        xlsx_sheet_s = None
        if upload_s is not None and Path(upload_s.name).suffix.lower() in [".xlsx", ".xlsm", ".xls"]:
            with st.expander("选择工作表与预览", expanded=True):
                tmp_path = _save_upload_to_disk(upload_s, uploads_dir)
                sheets = _xlsx_sheet_names(str(tmp_path))
                xlsx_sheet_s = st.selectbox("工作表", options=sheets, index=0, key="lp_short_sheet")
                try:
                    preview = _xlsx_preview_strict(str(tmp_path), xlsx_sheet_s, nrows=200)
                    st.dataframe(preview.head(40), use_container_width=True, hide_index=True, height=220)
                except Exception as e:
                    st.warning(f"预览失败：{e}")
        elif upload_s is not None and Path(upload_s.name).suffix.lower() == ".csv":
            with st.expander("预览（严格模板）", expanded=False):
                tmp_path = _save_upload_to_disk(upload_s, uploads_dir)
                try:
                    preview = _csv_preview_strict(str(tmp_path), nrows=200)
                    st.dataframe(preview.head(40), use_container_width=True, hide_index=True, height=220)
                except Exception as e:
                    st.warning(f"预览失败：{e}")

    with s2:
        st.markdown("###### ② 参考日与模型")
        ref_date_short = st.date_input("参考日 D", value=date.today(), key="short_ref_date")
        model_dir_short_text = st.text_input(
            "自定义模型目录（可选）",
            value="",
            placeholder="默认：price_shortterm_cutoff_relative_bundle/models/current",
            key="short_model_dir",
        )

    st.markdown("---")
    rs1, rs2 = st.columns([1, 2], gap="medium")
    with rs1:
        run_short = st.button("开始预测（96 小时）", type="primary", use_container_width=True, key="run_short")
    with rs2:
        st.info("需 `models/current` 下含 `meta.json`、`stage1_model.json`、`stage2_ridge.joblib`、`bias_table_dplus1_dplus2.csv`。")

    if run_short:
        with st.spinner("正在计算短周期预测…"):
            raw_path_s: Optional[Path] = None
            if upload_s is not None:
                raw_path_s = _save_upload_to_disk(upload_s, uploads_dir)
            elif history_path_text_s.strip():
                p = Path(history_path_text_s.strip())
                raw_path_s = p if p.is_absolute() else (PROJECT_ROOT / p)

            if raw_path_s is None:
                st.error("请上传文件或填写数据路径。")
                st.stop()

            history_path_s = _materialize_history_file_strict(raw_path_s, uploads_dir, xlsx_sheet=xlsx_sheet_s)
            # 异常值检测与可选自动处理（对 price_da_true）
            try:
                df_hist_s = pd.read_csv(history_path_s)
                with st.expander("数据预处理：异常值检测", expanded=False):
                    df_fixed_s, was_fixed_s = _render_outlier_panel(
                        df_hist_s,
                        time_col="datetime",
                        value_col="price_da_true",
                        panel_key="pp_short_pre",
                    )
                if was_fixed_s:
                    cleaned_path_s = uploads_dir / f"{history_path_s.stem}__cleaned.csv"
                    df_fixed_s.to_csv(cleaned_path_s, index=False, encoding="utf-8-sig")
                    history_path_s = cleaned_path_s
            except Exception as e:
                st.warning(f"异常值检测跳过：{e}")

            model_dir_s: Optional[Path] = None
            if model_dir_short_text.strip():
                p = Path(model_dir_short_text.strip())
                model_dir_s = p if p.is_absolute() else (PROJECT_ROOT / p)

            out_csv_s = runs_dir / f"shortterm_pred_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"

            out_path_s = _run_predict_only_short(
                history_path=history_path_s,
                reference_date=ref_date_short,
                model_dir=model_dir_s,
                out_csv=out_csv_s,
            )

            df_s = _read_preds(out_path_s)

        st.success("短周期预测已完成")
        if df_s.empty:
            st.warning("结果为空。")
            st.stop()

        df_s = _short_add_horizon_day(df_s)

        ms1, ms2, ms3, ms4 = st.columns(4)
        preds_s = df_s["price_da_pred"] if "price_da_pred" in df_s.columns else pd.Series(dtype=float)
        with ms1:
            st.metric("预测点数", f"{len(df_s)}")
        with ms2:
            st.metric("均价", f"{preds_s.mean():.2f}" if len(preds_s) else "—", help="元/MWh")
        with ms3:
            st.metric("最高", f"{preds_s.max():.2f}" if len(preds_s) else "—")
        with ms4:
            st.metric("最低", f"{preds_s.min():.2f}" if len(preds_s) else "—")

        st.caption(f"输出文件：`{out_path_s.name}`")

        st.markdown("##### 结果图表")
        gs1, gs2 = st.columns([2, 1], gap="medium")
        with gs1:
            color_dplus = st.toggle("按 D+ 日（1～4）分段着色", value=False, key="short_color_d")
        with gs2:
            st.download_button(
                "下载 CSV",
                data=out_path_s.read_bytes(),
                file_name=out_path_s.name,
                mime="text/csv",
                use_container_width=True,
                key="short_dl",
            )

        df_vs = df_s.copy()
        if "datetime" in df_vs.columns and "price_da_pred" in df_vs.columns:
            fig_s = _plot_forecast(
                df_vs,
                color_by="horizon_day" if color_dplus else "none",
                title="短周期 · D+1～D+4 预测电价（元/MWh）",
            )
            st.plotly_chart(fig_s, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True}, key="short_forecast")
        else:
            st.warning("缺少绘图所需列。")

        if "price_da_true" in df_s.columns and df_s["price_da_true"].notna().any():
            err = (df_s["price_da_pred"] - df_s["price_da_true"]).abs()
            st.caption(f"历史窗口内可比真实值：平均绝对误差 MAE ≈ {err.mean():.2f} 元/MWh（{err.notna().sum()} 点）")

        st.markdown("##### 明细（全部 96 行）")
        st.dataframe(df_s, use_container_width=True, hide_index=True, height=380)

with tab_predict_dir:
    st.markdown("##### 数据与参数")
    st.caption(
        "支持 **Parquet 日度宽表**，或直接上传/填写 **CSV、Excel（xlsx/xls）**："
        "同一文件内可用多个工作表分别存放日前、实时（表名含「日前」「实时」），或单表含「日前」「实时」列。"
        "预测「该特征行对应决策日」下 D+1～D+4 **日前日均价是否高于实时日均价**。"
    )

    d1, d2 = st.columns([1, 1], gap="large")
    with d1:
        st.markdown("###### ① 数据文件")
        up_dir = st.file_uploader(
            "上传 parquet / csv / xlsx",
            type=["parquet", "csv", "xlsx", "xls", "xlsm"],
            help="Parquet 为已生成的预测宽表；csv/xlsx 为原始日前+实时电价（与训练加载逻辑一致）。",
            label_visibility="collapsed",
            key="dir_upload",
        )
        path_dir = st.text_input(
            "或填写路径（项目内相对路径）",
            value="",
            placeholder="data/2023-2025全市场电价数据.xlsx 或 prediction_table_da_vs_rt_price_only.parquet",
            key="dir_path",
        )
        st.caption("解析规则：从第7行开始数据；第1列=时间；第2列=电价；Excel 通过工作表名识别「日前/实时」。")

    with d2:
        st.markdown("###### ② 行选择与模型")
        use_ref_dir = st.toggle("指定参考日（选用该日所在行）", value=False, key="dir_use_ref")
        ref_date_dir = st.date_input("特征表 date 列", value=date.today(), disabled=not use_ref_dir, key="dir_ref_date")
        algo_dir = st.selectbox("算法", ["both", "lgb", "xgb"], index=0, key="dir_algo")
        model_dir_dir_text = st.text_input(
            "模型目录（可选）",
            value="",
            placeholder="默认：price_da_vs_rt_bundle/models/current",
            key="dir_model",
        )

    st.markdown("---")
    rd1, rd2 = st.columns([1, 2], gap="medium")
    with rd1:
        run_dir = st.button("开始方向性预测", type="primary", use_container_width=True, key="run_dir")
    with rd2:
        st.info("需要 `models/current` 下 8 个模型文件及 `meta.json`（运行交付包训练可生成；默认纯电价特征）。")

    if run_dir:
        with st.spinner("正在推理…"):
            feat_path_d: Optional[Path] = None
            raw_path_d: Optional[Path] = None
            if up_dir is not None:
                feat_path_d = uploads_dir / f"da_vs_rt_features_{up_dir.name}"
                feat_path_d.write_bytes(up_dir.getbuffer())
            elif path_dir.strip():
                p = Path(path_dir.strip())
                feat_path_d = p if p.is_absolute() else (PROJECT_ROOT / p)

            if feat_path_d is None:
                st.error("请上传文件或填写路径。")
                st.stop()

            suf = feat_path_d.suffix.lower()
            if suf == ".parquet":
                raw_path_d = None
            else:
                raw_path_d = feat_path_d
                feat_path_d = None

            model_d: Optional[Path] = None
            if model_dir_dir_text.strip():
                p = Path(model_dir_dir_text.strip())
                model_d = p if p.is_absolute() else (PROJECT_ROOT / p)

            ref_str = ref_date_dir.strftime("%Y-%m-%d") if use_ref_dir else ""

            out_d = runs_dir / f"da_vs_rt_pred_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"

            try:
                out_path_d = _run_predict_direction(
                    features_path=feat_path_d,
                    raw_path=raw_path_d,
                    reference_date_str=ref_str,
                    model_dir=model_d,
                    algo=algo_dir,
                    out_csv=out_d,
                )
            except Exception as e:
                st.error(str(e))
                st.stop()

            df_dir = pd.read_csv(out_path_d)

        st.success("方向性预测已完成")

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("输出记录数", len(df_dir))
        with m2:
            if "prob_日前高于实时" in df_dir.columns:
                st.metric("平均概率（全记录）", f"{df_dir['prob_日前高于实时'].mean():.3f}")
        with m3:
            st.caption(f"文件：`{out_path_d.name}`")

        st.markdown("##### 结果图表")
        cbar, cdl = st.columns([3, 1])
        with cbar:
            fig_d = _plot_direction_bars(df_dir)
            st.plotly_chart(fig_d, use_container_width=True, key="dir_bars")
        with cdl:
            st.download_button(
                "下载 CSV",
                data=out_path_d.read_bytes(),
                file_name=out_path_d.name,
                mime="text/csv",
                use_container_width=True,
                key="dl_dir",
            )

        st.markdown("##### 明细")
        st.dataframe(df_dir, use_container_width=True, hide_index=True, height=320)

with tab_train:
    st.markdown("##### 训练与更新模型")
    st.caption("按模型类型选择子页；布局与预测页一致（数据区 + 参数区 + 主按钮）。")

    train_tab_long, train_tab_short, train_tab_dir = st.tabs(
        ["长周期 LightGBM", "短周期 XGB stacked", "方向性 日前vs实时"]
    )

    with train_tab_long:
        st.caption("调用 `price_longcycle_hourly_bundle/update_models_longcycle_hourly.py`，按参考日 D 的 D-6 12:00 截断。")

        t1, t2 = st.columns([1, 1], gap="large")
        with t1:
            st.markdown("###### ① 训练数据")
            train_upload = st.file_uploader(
                "训练数据文件",
                type=["csv", "parquet", "xlsx", "xls", "xlsm"],
                key="train_upload",
                label_visibility="collapsed",
            )
            train_path_text = st.text_input("或数据路径", value="", key="train_path_text")
            st.caption("解析规则：从第7行开始数据；第1列=时间；第2列=电价。无需选择 sheet/跳行/列名。")
            train_xlsx_sheet = None
            if train_upload is not None and Path(train_upload.name).suffix.lower() in [".xlsx", ".xlsm", ".xls"]:
                with st.expander("选择工作表与预览", expanded=True):
                    tmp_path = _save_upload_to_disk(train_upload, uploads_dir)
                    sheets = _xlsx_sheet_names(str(tmp_path))
                    train_xlsx_sheet = st.selectbox("工作表", options=sheets, index=0, key="lp_train_long_sheet")
                    try:
                        preview = _xlsx_preview_strict(str(tmp_path), train_xlsx_sheet, nrows=200)
                        st.dataframe(preview.head(40), use_container_width=True, hide_index=True, height=200)
                    except Exception as e:
                        st.warning(f"预览失败：{e}")
            elif train_upload is not None and Path(train_upload.name).suffix.lower() == ".csv":
                with st.expander("预览（严格模板）", expanded=False):
                    tmp_path = _save_upload_to_disk(train_upload, uploads_dir)
                    try:
                        preview = _csv_preview_strict(str(tmp_path), nrows=200)
                        st.dataframe(preview.head(40), use_container_width=True, hide_index=True, height=200)
                    except Exception as e:
                        st.warning(f"预览失败：{e}")

        with t2:
            st.markdown("###### ② 训练参数")
            reference_date = st.date_input("参考日 D（截断用）", value=date.today(), key="ref_date")
            train_horizon_months = st.selectbox("训练后预测月数", [1, 2, 3], index=2, key="train_horizon")
            no_predict = st.toggle("仅训练，不生成预测文件", value=False, key="no_predict")
            st.markdown("**列覆盖（可选）**")
            time_col_override = st.text_input("时间列名", value="", key="time_col_override")
            target_col_override = st.text_input("目标列名", value="", key="target_col_override")

        train_btn = st.button("开始训练 / 更新长周期模型", type="primary", use_container_width=True, key="train_btn")

        if train_btn:
            with st.spinner("长周期训练中，可能需要数分钟…"):
                raw_path: Optional[Path] = None
                if train_upload is not None:
                    raw_path = _save_upload_to_disk(train_upload, uploads_dir)
                elif train_path_text.strip():
                    p = Path(train_path_text.strip())
                    raw_path = p if p.is_absolute() else (PROJECT_ROOT / p)

                if raw_path is None:
                    st.error("请上传训练数据或填写路径。")
                    st.stop()

                data_path = _materialize_history_file_strict(raw_path, uploads_dir, xlsx_sheet=train_xlsx_sheet)
                # 异常值检测与可选自动处理
                try:
                    df_train = pd.read_csv(data_path)
                    with st.expander("数据预处理：异常值检测", expanded=False):
                        df_train_fixed, was_train_fixed = _render_outlier_panel(
                            df_train,
                            time_col="datetime",
                            value_col="price_da_true",
                            panel_key="pp_train_long_pre",
                        )
                    if was_train_fixed:
                        cleaned_train = uploads_dir / f"{data_path.stem}__cleaned.csv"
                        df_train_fixed.to_csv(cleaned_train, index=False, encoding="utf-8-sig")
                        data_path = cleaned_train
                except Exception as e:
                    st.warning(f"异常值检测跳过：{e}")

                cmd = [
                    sys.executable,
                    str(TRAIN_SCRIPT_LONG),
                    "--data",
                    str(data_path),
                    "--reference_date",
                    reference_date.strftime("%Y-%m-%d"),
                    "--horizon_months",
                    str(int(train_horizon_months)),
                ]
                if no_predict:
                    cmd.append("--no_predict")
                # 严格模板下无需列名覆盖（固定为 datetime + price_da_true）

                proc = subprocess.run(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                    env=os.environ.copy(),
                )
                if proc.returncode != 0:
                    msg = (proc.stderr or proc.stdout or "").strip()
                    st.error("训练失败")
                    st.code(msg)
                    st.stop()

                st.success("长周期训练完成，`price_longcycle_hourly_bundle/models/current` 已更新。")
                with st.expander("查看脚本输出", expanded=False):
                    st.code((proc.stdout or "").strip() or "(无标准输出)")

                metrics_dir = BUNDLE_LONG / "metrics"
                hist_path = metrics_dir / "metrics_history.csv"
                if hist_path.exists():
                    try:
                        hist_df = pd.read_csv(hist_path)
                        st.markdown("##### 指标历史（最近 20 条）")
                        st.dataframe(hist_df.tail(20), use_container_width=True, hide_index=True, height=320)
                        st.download_button(
                            "下载 metrics_history.csv",
                            data=hist_path.read_bytes(),
                            file_name="metrics_history.csv",
                            mime="text/csv",
                            key="dl_hist_long",
                        )
                    except Exception:
                        pass

    with train_tab_short:
        st.caption(
            "调用 `price_shortterm_cutoff_relative_bundle/train_shortterm_cutoff_relative_stacked.py`；"
            "按 reference_date 6:2:2 划分，输出写入该包 `models/current/`。"
        )

        u1, u2 = st.columns([1, 1], gap="large")
        with u1:
            st.markdown("###### ① 训练数据")
            st_upload_s = st.file_uploader(
                "训练数据文件",
                type=["csv", "parquet", "xlsx", "xls", "xlsm"],
                key="st_train_upload",
                label_visibility="collapsed",
            )
            st_path_text = st.text_input("或数据路径", value="", key="st_train_path")
            st.caption("解析规则：从第7行开始数据；第1列=时间；第2列=电价。无需选择 sheet/跳行/列名。")
            st_xlsx_sheet = None
            if st_upload_s is not None and Path(st_upload_s.name).suffix.lower() in [".xlsx", ".xlsm", ".xls"]:
                with st.expander("选择工作表与预览", expanded=True):
                    tmp = _save_upload_to_disk(st_upload_s, uploads_dir)
                    sheets = _xlsx_sheet_names(str(tmp))
                    st_xlsx_sheet = st.selectbox("工作表", options=sheets, index=0, key="lp_train_short_sheet")
                    try:
                        pv = _xlsx_preview_strict(str(tmp), st_xlsx_sheet, nrows=200)
                        st.dataframe(pv.head(40), use_container_width=True, hide_index=True, height=200)
                    except Exception as e:
                        st.warning(f"预览失败：{e}")
            elif st_upload_s is not None and Path(st_upload_s.name).suffix.lower() == ".csv":
                with st.expander("预览（严格模板）", expanded=False):
                    tmp = _save_upload_to_disk(st_upload_s, uploads_dir)
                    try:
                        pv = _csv_preview_strict(str(tmp), nrows=200)
                        st.dataframe(pv.head(40), use_container_width=True, hide_index=True, height=200)
                    except Exception as e:
                        st.warning(f"预览失败：{e}")

        with u2:
            st.markdown("###### ② 训练参数")
            with st.expander("高级（可选）", expanded=False):
                st_latency = st.number_input("latency_days", value=6.0, min_value=0.0, max_value=14.0, step=0.5, key="st_lat")
                st_cutoff_h = st.number_input("cutoff_hour", value=12, min_value=0, max_value=23, step=1, key="st_cut")
                st_oof = st.number_input("OOF 折数", value=5, min_value=2, max_value=10, step=1, key="st_oof")
            st.caption("严格模板下无需列名覆盖（固定为 datetime + price_da_true）。")

        st.markdown("---")
        st.info("需足够长的历史以使可用 reference_date ≥ 50；训练耗时可能较长。")
        train_short_btn = st.button("开始训练 / 更新短周期模型", type="primary", use_container_width=True, key="train_short_btn")

        if train_short_btn:
            with st.spinner("短周期训练中，可能需要较长时间…"):
                raw_st: Optional[Path] = None
                if st_upload_s is not None:
                    raw_st = _save_upload_to_disk(st_upload_s, uploads_dir)
                elif st_path_text.strip():
                    p = Path(st_path_text.strip())
                    raw_st = p if p.is_absolute() else (PROJECT_ROOT / p)

                if raw_st is None:
                    st.error("请上传训练数据或填写路径。")
                    st.stop()

                data_st = _materialize_history_file_strict(raw_st, uploads_dir, xlsx_sheet=st_xlsx_sheet)
                # 异常值检测与可选自动处理
                try:
                    df_train_s = pd.read_csv(data_st)
                    with st.expander("数据预处理：异常值检测", expanded=False):
                        df_train_s_fixed, was_train_s_fixed = _render_outlier_panel(
                            df_train_s,
                            time_col="datetime",
                            value_col="price_da_true",
                            panel_key="pp_train_short_pre",
                        )
                    if was_train_s_fixed:
                        cleaned_train_s = uploads_dir / f"{data_st.stem}__cleaned.csv"
                        df_train_s_fixed.to_csv(cleaned_train_s, index=False, encoding="utf-8-sig")
                        data_st = cleaned_train_s
                except Exception as e:
                    st.warning(f"异常值检测跳过：{e}")

                cmd_st = [
                    sys.executable,
                    str(TRAIN_SCRIPT_SHORT),
                    "--data",
                    str(data_st),
                    "--latency_days",
                    str(float(st_latency)),
                    "--cutoff_hour",
                    str(int(st_cutoff_h)),
                    "--oof_folds",
                    str(int(st_oof)),
                ]
                # 严格模板下无需列名覆盖

                proc_st = subprocess.run(
                    cmd_st,
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                    env=os.environ.copy(),
                )
                if proc_st.returncode != 0:
                    st.error("短周期训练失败")
                    st.code((proc_st.stderr or proc_st.stdout or "").strip())
                    st.stop()

                st.success("短周期训练完成，`price_shortterm_cutoff_relative_bundle/models/current` 已更新。")
                with st.expander("查看脚本输出", expanded=False):
                    st.code((proc_st.stdout or "").strip() or "(无标准输出)")

                mdir = BUNDLE_SHORT / "metrics"
                if mdir.exists():
                    csvs = sorted(mdir.glob("xgb_shortterm_hourly_cutoff_relative_stacked_6_2_2_metrics_*.csv"))
                    if csvs:
                        latest = csvs[-1]
                        try:
                            st.markdown("##### 最新指标文件")
                            st.caption(str(latest.relative_to(PROJECT_ROOT)))
                            st.dataframe(pd.read_csv(latest), use_container_width=True, hide_index=True, height=280)
                            st.download_button(
                                "下载该指标 CSV",
                                data=latest.read_bytes(),
                                file_name=latest.name,
                                mime="text/csv",
                                key="dl_metrics_short",
                            )
                        except Exception:
                            pass

    with train_tab_dir:
        st.caption(
            "调用 `price_da_vs_rt_bundle/train_da_vs_rt.py`。"
            "默认从 **data/2023-2025全市场电价数据.xlsx** 做纯电价特征训练；也可上传 **parquet 宽表**（`--data`）或 **csv/xlsx 电价**（`--raw`）。"
        )

        z1, z2 = st.columns([1, 1], gap="large")
        with z1:
            st.markdown("###### ① 训练数据")
            z_upload = st.file_uploader(
                "上传 parquet / csv / xlsx",
                type=["parquet", "csv", "xlsx", "xls", "xlsm"],
                key="dir_train_upload",
                label_visibility="collapsed",
            )
            z_path = st.text_input(
                "或数据路径",
                value="",
                placeholder="留空=默认 data 下全市场 xlsx；或填 parquet/csv/xlsx 路径",
                key="dir_train_path",
            )
            st.caption("解析规则：从第7行开始数据；第1列=时间；第2列=电价；Excel 通过工作表名识别「日前/实时」。")

        with z2:
            st.markdown("###### ② 说明")
            st.markdown(
                f'<p style="font-size:0.9rem;color:{_TEXT_MUTED};line-height:1.55;margin:0;">'
                "不上传、不填路径时使用项目内默认全市场 Excel。"
                "Parquet 走 <code>--data</code>；csv/xlsx 走 <code>--raw</code>。</p>",
                unsafe_allow_html=True,
            )

        train_dir_btn = st.button(
            "开始训练 / 更新方向性模型",
            type="primary",
            use_container_width=True,
            key="train_dir_btn",
        )

        if train_dir_btn:
            with st.spinner("方向性模型训练中…"):
                data_dtv: Optional[Path] = None
                if z_upload is not None:
                    data_dtv = uploads_dir / f"da_vs_rt_train_{z_upload.name}"
                    data_dtv.write_bytes(z_upload.getbuffer())
                elif z_path.strip():
                    p = Path(z_path.strip())
                    data_dtv = p if p.is_absolute() else (PROJECT_ROOT / p)

                cmd_d = [sys.executable, str(TRAIN_SCRIPT_DIR)]
                if data_dtv is not None:
                    suf_t = data_dtv.suffix.lower()
                    if suf_t == ".parquet":
                        cmd_d += ["--data", str(data_dtv)]
                    else:
                        cmd_d += ["--raw", str(data_dtv)]

                proc_d = subprocess.run(
                    cmd_d,
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                    env=os.environ.copy(),
                )
                if proc_d.returncode != 0:
                    st.error("方向性训练失败")
                    st.code((proc_d.stderr or proc_d.stdout or "").strip())
                    st.stop()

                st.success("方向性训练完成，`price_da_vs_rt_bundle/models/current` 已更新。")
                with st.expander("查看脚本输出", expanded=False):
                    st.code((proc_d.stdout or "").strip() or "(无标准输出)")

                m_test = BUNDLE_DIR / "metrics" / "price_da_vs_rt_test_metrics.csv"
                m_val = BUNDLE_DIR / "metrics" / "price_da_vs_rt_val_metrics.csv"
                if m_test.exists():
                    try:
                        st.markdown("##### 测试集指标")
                        st.dataframe(pd.read_csv(m_test), use_container_width=True, hide_index=True, height=260)
                        st.download_button(
                            "下载 test 指标",
                            data=m_test.read_bytes(),
                            file_name=m_test.name,
                            mime="text/csv",
                            key="dl_dtv_test",
                        )
                    except Exception:
                        pass
                if m_val.exists():
                    try:
                        st.markdown("##### 验证集指标")
                        st.dataframe(pd.read_csv(m_val), use_container_width=True, hide_index=True, height=260)
                        st.download_button(
                            "下载 val 指标",
                            data=m_val.read_bytes(),
                            file_name=m_val.name,
                            mime="text/csv",
                            key="dl_dtv_val",
                        )
                    except Exception:
                        pass
