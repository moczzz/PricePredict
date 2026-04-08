from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


def _sin_cos(x: np.ndarray, period: float) -> Tuple[np.ndarray, np.ndarray]:
    ang = 2.0 * np.pi * (x.astype(float) / float(period))
    return np.sin(ang), np.cos(ang)


def _ensure_datetime_col(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col])
    return out


def _hourly_calendar_features(dt: pd.DatetimeIndex) -> pd.DataFrame:
    # 只用“未来可知”的日历特征（小时/星期/节假日/工作日）
    import holidays

    df = pd.DataFrame({"datetime": pd.to_datetime(dt)})
    df["weekday"] = df["datetime"].dt.dayofweek.astype(int)
    df["hour"] = df["datetime"].dt.hour.astype(int)
    years = range(int(df["datetime"].dt.year.min()), int(df["datetime"].dt.year.max()) + 2)
    china_holidays = holidays.China(years=years)
    df["is_holiday"] = df["datetime"].dt.date.isin(china_holidays).astype(int)
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["is_workday"] = ((df["weekday"] < 5) & (df["is_holiday"] == 0)).astype(int)

    h_sin, h_cos = _sin_cos(df["hour"].values, 24.0)
    w_sin, w_cos = _sin_cos(df["weekday"].values, 7.0)
    df["hour_sin"] = h_sin
    df["hour_cos"] = h_cos
    df["wday_sin"] = w_sin
    df["wday_cos"] = w_cos
    return df[
        ["datetime", "hour_sin", "hour_cos", "wday_sin", "wday_cos", "is_holiday", "is_weekend", "is_workday"]
    ]


@dataclass(frozen=True)
class LstmDplus1Dplus4Config:
    lookback_hours: int = 30 * 24
    horizon_hours: int = 96  # D+1~D+4 逐小时
    latency_days: float = 5.0
    cutoff_hour: int = 12

    # 训练样本构造：参考日 D 的取样频率（默认每天一个样本）
    reference_stride_days: int = 1

    # 归一化（仅对价格）
    y_mean: float = 0.0
    y_std: float = 1.0

    # 模型结构
    input_dim: int = 1 + 7  # price + (hour_sin/cos,wday_sin/cos,is_holiday,is_weekend,is_workday)
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1

    # 训练超参（脚本里也可覆盖）
    lr: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 30
    seed: int = 42

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @staticmethod
    def from_json(s: str) -> "LstmDplus1Dplus4Config":
        return LstmDplus1Dplus4Config(**json.loads(s))


def build_reference_dates(
    df: pd.DataFrame,
    time_col: str,
    start: Optional[Union[str, pd.Timestamp]] = None,
    end: Optional[Union[str, pd.Timestamp]] = None,
    stride_days: int = 1,
) -> List[pd.Timestamp]:
    d = _ensure_datetime_col(df, time_col).sort_values(time_col)
    ts_min = pd.to_datetime(d[time_col].min()).normalize()
    ts_max = pd.to_datetime(d[time_col].max()).normalize()
    s = pd.to_datetime(start).normalize() if start else ts_min
    e = pd.to_datetime(end).normalize() if end else ts_max
    s = max(s, ts_min)
    e = min(e, ts_max)
    if e < s:
        return []
    return list(pd.date_range(s, e, freq=f"{max(int(stride_days),1)}D"))


def _extract_supervised_sample(
    df_full: pd.DataFrame,
    reference_date: pd.Timestamp,
    cfg: LstmDplus1Dplus4Config,
    time_col: str = "datetime",
    target_col: str = "y",
    tz: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    按“预测参考日 D”构造一个样本：
    - 训练可用数据截至 cutoff = (D - latency_days) 12:00
    - 输入：cutoff 往前 lookback_hours 的小时序列（含 cutoff）
    - 输出：D+1 00:00 起未来 96 小时电价
    """
    from src.utils.data_latency import compute_d_minus_cutoff

    d = df_full[[time_col, target_col]].copy()
    d[time_col] = pd.to_datetime(d[time_col])
    if tz:
        if d[time_col].dt.tz is None:
            d[time_col] = d[time_col].dt.tz_localize(tz)
        else:
            d[time_col] = d[time_col].dt.tz_convert(tz)

    d = d.dropna(subset=[time_col, target_col]).sort_values(time_col)

    ref = pd.to_datetime(reference_date).normalize()
    if tz:
        if ref.tzinfo is None:
            ref = ref.tz_localize(tz)
        else:
            ref = ref.tz_convert(tz)

    cutoff = compute_d_minus_cutoff(ref, latency_days=cfg.latency_days, cutoff_hour=cfg.cutoff_hour, tz=tz)

    x_end = cutoff
    x_start = x_end - pd.Timedelta(hours=int(cfg.lookback_hours) - 1)

    y_start = ref + pd.Timedelta(days=1)
    y_end = y_start + pd.Timedelta(hours=int(cfg.horizon_hours) - 1)

    # 取输入窗口与输出窗口
    x_df = d[(d[time_col] >= x_start) & (d[time_col] <= x_end)].copy()
    y_df = d[(d[time_col] >= y_start) & (d[time_col] <= y_end)].copy()

    # 必须严格满足小时连续长度
    if len(x_df) != int(cfg.lookback_hours) or len(y_df) != int(cfg.horizon_hours):
        return None

    # 连续性校验（避免缺小时导致隐形泄漏/错位）
    x_dt = pd.date_range(x_start, x_end, freq="H", tz=x_df[time_col].dt.tz)
    y_dt = pd.date_range(y_start, y_end, freq="H", tz=y_df[time_col].dt.tz)
    if not x_df[time_col].reset_index(drop=True).equals(pd.Series(x_dt)):
        return None
    if not y_df[time_col].reset_index(drop=True).equals(pd.Series(y_dt)):
        return None

    x_cal = _hourly_calendar_features(pd.DatetimeIndex(x_dt))
    x_price = x_df[target_col].astype(float).to_numpy().reshape(-1, 1)
    x_feat = np.concatenate(
        [
            x_price,
            x_cal.drop(columns=["datetime"]).to_numpy(dtype=float),
        ],
        axis=1,
    ).astype(np.float32)
    y = y_df[target_col].astype(float).to_numpy(dtype=np.float32)
    return x_feat, y


def build_supervised_dataset(
    df_full: pd.DataFrame,
    reference_dates: Sequence[Union[str, pd.Timestamp]],
    cfg: LstmDplus1Dplus4Config,
    time_col: str = "datetime",
    target_col: str = "y",
    tz: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    refs_ok: List[pd.Timestamp] = []
    for r in reference_dates:
        ref = pd.to_datetime(r).normalize()
        sample = _extract_supervised_sample(
            df_full=df_full,
            reference_date=ref,
            cfg=cfg,
            time_col=time_col,
            target_col=target_col,
            tz=tz,
        )
        if sample is None:
            continue
        x, y = sample
        xs.append(x)
        ys.append(y)
        refs_ok.append(ref)

    if not xs:
        return np.empty((0, int(cfg.lookback_hours), cfg.input_dim), dtype=np.float32), np.empty((0, cfg.horizon_hours), dtype=np.float32), []

    X = np.stack(xs, axis=0).astype(np.float32)
    Y = np.stack(ys, axis=0).astype(np.float32)
    return X, Y, refs_ok


def fit_price_scaler(Y: np.ndarray) -> Tuple[float, float]:
    y = np.asarray(Y).reshape(-1)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return 0.0, 1.0
    mean = float(np.mean(y))
    std = float(np.std(y))
    if std < 1e-6:
        std = 1.0
    return mean, std


def transform_price(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (x - float(mean)) / float(std)


def inverse_transform_price(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return x * float(std) + float(mean)


def make_future_calendar_features(
    reference_date: Union[str, pd.Timestamp],
    horizon_hours: int = 96,
    tz: Optional[str] = None,
) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    ref = pd.to_datetime(reference_date).normalize()
    if tz:
        if ref.tzinfo is None:
            ref = ref.tz_localize(tz)
        else:
            ref = ref.tz_convert(tz)
    y_start = ref + pd.Timedelta(days=1)
    y_end = y_start + pd.Timedelta(hours=int(horizon_hours) - 1)
    fut_dt = pd.date_range(y_start, y_end, freq="H", tz=ref.tz)
    fut_cal = _hourly_calendar_features(pd.DatetimeIndex(fut_dt))
    fut_feat = fut_cal.drop(columns=["datetime"]).to_numpy(dtype=np.float32)
    return fut_dt, fut_feat


def save_artifacts(
    out_dir: Union[str, Path],
    cfg: LstmDplus1Dplus4Config,
    state_dict: Dict,
    extra: Optional[dict] = None,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(cfg.to_json(), encoding="utf-8")
    import torch

    torch.save(state_dict, out / "model_state.pt")
    (out / "extra.json").write_text(json.dumps(extra or {}, ensure_ascii=False, indent=2), encoding="utf-8")


def load_artifacts(model_dir: Union[str, Path]) -> Tuple[LstmDplus1Dplus4Config, Dict]:
    p = Path(model_dir)
    cfg = LstmDplus1Dplus4Config.from_json((p / "config.json").read_text(encoding="utf-8"))
    import torch

    state_dict = torch.load(p / "model_state.pt", map_location="cpu", weights_only=True)
    extra_path = p / "extra.json"
    extra = json.loads(extra_path.read_text(encoding="utf-8")) if extra_path.exists() else {}
    return cfg, {"state_dict": state_dict, "extra": extra}


def build_model(cfg: LstmDplus1Dplus4Config):
    import torch
    import torch.nn as nn

    class _Model(nn.Module):
        def __init__(self, c: LstmDplus1Dplus4Config):
            super().__init__()
            self.cfg = c
            self.encoder = nn.LSTM(
                input_size=int(c.input_dim),
                hidden_size=int(c.hidden_size),
                num_layers=int(c.num_layers),
                dropout=float(c.dropout) if int(c.num_layers) > 1 else 0.0,
                batch_first=True,
            )
            # future calendar features: 7 dims * horizon
            fut_dim = int(c.horizon_hours) * 7
            self.head = nn.Sequential(
                nn.Linear(int(c.hidden_size) + fut_dim, int(c.hidden_size)),
                nn.ReLU(),
                nn.Dropout(float(c.dropout)),
                nn.Linear(int(c.hidden_size), int(c.horizon_hours)),
            )

        def forward(self, x: torch.Tensor, fut_cal_flat: torch.Tensor) -> torch.Tensor:
            # x: [B, T, input_dim]
            _, (h_n, _) = self.encoder(x)
            h = h_n[-1]  # [B, hidden]
            z = torch.cat([h, fut_cal_flat], dim=1)
            return self.head(z)

    return _Model(cfg)

