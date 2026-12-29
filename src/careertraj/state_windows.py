"""State 窗口数据集构建（规格书 §3.1）。

每个选手按日期排序后，以 size=20 / stride=5 滑窗，窗内对每个数值通道计算
mean / std / trend(线性斜率)，对类别通道计算占比，得到 state signature 向量。

防泄漏设计：
- 窗口严格在单个选手内部滑动，绝不跨选手；
- z-score scaler 只在 train split 选手的窗口上拟合（fit_on: train），
  val/test 只做 transform；
- 划分唯一来源是 careertraj.split 落盘的 splits.json。
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import yaml

from .paths import (
    PLAYER_MATCHES_PARQUET,
    PROJECT_ROOT,
    STATE_SCALER_JSON,
    STATE_WINDOWS_PARQUET,
)
from .split import load_splits

log = logging.getLogger(__name__)

CONFIG_PATH = PROJECT_ROOT / "configs" / "state_windows.yaml"


def load_config(path: str | None = None) -> dict:
    p = PROJECT_ROOT / "configs" / path if path else CONFIG_PATH
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _prepare_player_matches(cfg: dict) -> pd.DataFrame:
    """读取 token 表，按配置过滤并派生通道。"""
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET)
    pm["date"] = pd.to_datetime(pm["date"])
    dr = cfg["date_range"]
    pm = pm[(pm["date"] >= dr["start"]) & (pm["date"] <= dr["end"])]
    pm = pm[~pm["tier"].isin(cfg["exclude_tiers"])]
    pm = pm.copy()
    # 派生通道
    pm["opp_rank_log1p"] = np.log1p(pm["opp_rank"].astype("float64"))
    pm["is_best_of_5"] = (pm["best_of"] == 5).astype("float64")
    pm = pm.sort_values(["player_id", "date", "career_match_no"], kind="mergesort")
    return pm


def _window_stats(values: np.ndarray) -> tuple[float, float, float]:
    """nan-aware mean / std / 线性斜率（对窗内序号 0..n-1 回归）。

    全 nan 或有效点 < 3 时斜率记 nan；均值在无有效点时为 nan。
    """
    valid = ~np.isnan(values)
    n = int(valid.sum())
    if n == 0:
        return np.nan, np.nan, np.nan
    v = values[valid]
    mean = float(v.mean())
    std = float(v.std(ddof=1)) if n > 1 else 0.0
    if n < 3:
        return mean, std, np.nan
    x = np.arange(len(values), dtype="float64")[valid]
    # 斜率 = cov(x,v)/var(x)，手写避免 sklearn 依赖
    x_c = x - x.mean()
    denom = float((x_c**2).sum())
    trend = float((x_c * (v - v.mean())).sum() / denom) if denom > 0 else 0.0
    return mean, std, trend


def build_windows(pm: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """逐选手滑窗，返回一行一窗口的宽表（未归一化）。"""
    size, stride, min_m = cfg["window"]["size"], cfg["window"]["stride"], cfg["window"]["min_matches"]
    stats3 = cfg["channels"]["stats3"]
    shares = cfg["channels"]["shares"]
    booleans = cfg["channels"]["booleans"]

    records: list[dict] = []
    meta_cols = ["player_id", "player_name", "tour", "date", "career_match_no", "surface", "tier"]
    for pid, g in pm.groupby("player_id", sort=False):
        n = len(g)
        if n < min_m:
            continue
        vals = {c: g[c].to_numpy(dtype="float64", na_value=np.nan) for c in stats3 + booleans}
        surf = g["surface"].to_numpy()
        tier = g["tier"].to_numpy()
        meta = g[meta_cols]
        for start in range(0, n - size + 1, stride):
            end = start + size  # 右开
            rec: dict = {}
            for c in stats3:
                mean, std, trend = _window_stats(vals[c][start:end])
                rec[f"mean__{c}"] = mean
                rec[f"std__{c}"] = std
                rec[f"trend__{c}"] = trend
            for level in shares["surface"]:
                rec[f"share__surface_{level}"] = float(np.mean(surf[start:end] == level))
            for level in shares["tier"]:
                rec[f"share__tier_{level}"] = float(np.mean(tier[start:end] == level))
            for c in booleans:
                rec[f"mean__{c}"] = float(np.nanmean(vals[c][start:end]))
            m = meta.iloc[end - 1]
            rec.update(
                window_id=f"{pid}:{int(m['career_match_no'])}",
                player_id=pid,
                player_name=m["player_name"],
                tour=m["tour"],
                start_date=meta.iloc[start]["date"],
                end_date=m["date"],
                end_career_match_no=int(m["career_match_no"]),
            )
            records.append(rec)
    df = pd.DataFrame.from_records(records)
    return df


FEATURE_PREFIXES = ("mean__", "std__", "trend__", "share__")


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]


def fit_scaler(windows: pd.DataFrame, splits: dict[str, list[str]], cfg: dict) -> dict:
    """在 train 选手窗口上按 tour 分层拟合 z-score 参数。"""
    feats = feature_columns(windows)
    fit_split = cfg["normalization"]["fit_on"]
    train_ids = set(splits[fit_split])
    mask = windows["player_id"].astype(str).isin(train_ids)
    scaler: dict[str, dict[str, dict[str, float]]] = {}
    for tour, g in windows[mask].groupby("tour"):
        scaler[tour] = {}
        for c in feats:
            v = g[c].to_numpy(dtype="float64")
            mu = float(np.nanmean(v))
            sd = float(np.nanstd(v))
            scaler[tour][c] = {"mean": mu, "std": sd if sd > 1e-12 else 1.0}
    return scaler


def apply_scaler(windows: pd.DataFrame, scaler: dict) -> pd.DataFrame:
    """按 tour 应用 z-score；归一化后仍 nan 的填 0（缺失=均值，等效于不携带信息）。"""
    feats = feature_columns(windows)
    out = windows.copy()
    for tour, params in scaler.items():
        idx = out.index[out["tour"] == tour]
        if len(idx) == 0:
            continue
        mat = out.loc[idx, feats].to_numpy(dtype="float64")
        mu = np.array([params[c]["mean"] for c in feats])
        sd = np.array([params[c]["std"] for c in feats])
        out.loc[idx, feats] = (mat - mu) / sd
    return out.fillna({c: 0.0 for c in feats})


def build(save: bool = True, config_name: str | None = None,
          out_tag: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """全流程：读数 -> 滑窗 -> 拟合 scaler -> 归一化 -> 落盘。

    返回 (raw_windows, norm_windows)。out_tag 非空时产物名加后缀（如 _2005）。
    """
    cfg = load_config(config_name)
    log.info("loading player_matches ...")
    pm = _prepare_player_matches(cfg)
    log.info("players in range: %d, tokens: %d", pm.player_id.nunique(), len(pm))
    windows = build_windows(pm, cfg)
    log.info("windows built: %d (%d players)", len(windows), windows.player_id.nunique())

    splits = load_splits()
    scaler = fit_scaler(windows, splits, cfg)
    norm = apply_scaler(windows, scaler)

    if save:
        out_raw = STATE_WINDOWS_PARQUET.with_name(f"state_windows{out_tag}.parquet")
        out_norm = STATE_WINDOWS_PARQUET.with_name(f"state_windows{out_tag}_norm.parquet")
        out_scaler = STATE_SCALER_JSON.with_name(f"state_windows{out_tag}_scaler.json")
        windows.to_parquet(out_raw, index=False)
        norm.to_parquet(out_norm, index=False)
        out_scaler.write_text(
            json.dumps(
                {
                    "config": config_name or CONFIG_PATH.name,
                    "fit_on": cfg["normalization"]["fit_on"],
                    "group_by": cfg["normalization"]["group_by"],
                    "n_features": len(feature_columns(windows)),
                    "params": scaler,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        log.info("saved -> %s (+_norm, scaler json)", out_raw)
    return windows, norm


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="configs/ 下的配置名，默认 state_windows.yaml")
    ap.add_argument("--tag", default="", help="产物名后缀，如 _2005")
    a = ap.parse_args()
    raw, norm = build(config_name=a.config, out_tag=a.tag)
    print(f"windows: {len(raw)}, players: {raw.player_id.nunique()}, features: {len(feature_columns(raw))}")
