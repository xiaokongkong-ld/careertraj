"""预训练数据集：state 窗口对应的逐场 token 序列。

样本 = 一个 state 窗口（默认 20 场），token = 选手视角的一场比赛：
- 数值通道（与 state_windows.yaml 的 stats3 对齐，做 tour 分层 z-score）；
- 类别通道 surface / tier → embedding index；
- 窗口附带 cluster 标签（k-means on 手工 signature，见 clusters.py），供 InfoNCE 用。

归一化 scaler 只在 train split 选手上拟合（token_scaler.json）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:  # torch is only required for the training-time Dataset classes below
    import torch
    from torch.utils.data import Dataset
except ImportError:  # keep scaler/window utilities importable on CPU-only boxes
    torch = None

    class Dataset:  # minimal stand-in so the class definition still binds
        pass

from .paths import (OPP_VOCAB_JSON, PLAYER_MATCHES_PARQUET, PROCESSED_DIR,
                    PROJECT_ROOT, STATE_WINDOWS_PARQUET)
from .split import load_splits

import os as _os
TOKEN_SCALER_JSON = Path(_os.environ["CAREERTRAJ_TOKEN_SCALER"]) if _os.environ.get("CAREERTRAJ_TOKEN_SCALER") else PROCESSED_DIR / "token_scaler.json"

SURFACE_VOCAB = ["Hard", "Clay", "Grass", "Carpet", "Other"]
TIER_VOCAB = ["G", "F", "M1000", "mid", "low", "O", "Other"]


def numeric_channels() -> list[str]:
    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "state_windows.yaml").read_text(encoding="utf-8")
    )
    return list(cfg["channels"]["stats3"])


def fit_token_scaler(save: bool = True) -> dict:
    """在 train 选手、2010+、非团体赛的 token 上按 tour 拟合 z-score。

    拟合数据截止到预训练语料截止日（2021-12-31），与论文的 corpus cutoff
    声明保持一致；在此之前该函数曾按 date_range.end（2026 年底）拟合，
    会让截止后的分布信息渗入归一化常数（审稿意见 M2）。"""
    PRETRAIN_CORPUS_CUTOFF = "2021-12-31"
    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "state_windows.yaml").read_text(encoding="utf-8")
    )
    chans = numeric_channels()
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET)
    pm["date"] = pd.to_datetime(pm["date"])
    pm = pm[
        (pm["date"] >= cfg["date_range"]["start"])
        & (pm["date"] <= min(str(cfg["date_range"]["end"]), PRETRAIN_CORPUS_CUTOFF))
        & (~pm["tier"].isin(cfg["exclude_tiers"]))
    ]
    pm = pm.copy()
    pm["opp_rank_log1p"] = np.log1p(pm["opp_rank"].astype("float64"))
    pm["is_best_of_5"] = (pm["best_of"] == 5).astype("float64")
    train_ids = set(load_splits()["train"])
    pm = pm[pm["player_id"].astype(str).isin(train_ids)]

    scaler: dict[str, dict[str, dict[str, float]]] = {}
    for tour, g in pm.groupby("tour"):
        scaler[tour] = {}
        for c in chans:
            v = g[c].to_numpy(dtype="float64")
            mu = float(np.nanmean(v))
            sd = float(np.nanstd(v))
            scaler[tour][c] = {"mean": mu, "std": sd if sd > 1e-12 else 1.0}
    if save:
        TOKEN_SCALER_JSON.write_text(
            json.dumps({"fit_on": "train", "channels": chans, "params": scaler}),
            encoding="utf-8",
        )
    return scaler


def load_token_scaler() -> dict:
    if not TOKEN_SCALER_JSON.exists():
        raise FileNotFoundError("token_scaler.json 不存在，先运行 fit_token_scaler")
    return json.loads(TOKEN_SCALER_JSON.read_text(encoding="utf-8"))


class WindowTokenDataset(Dataset):
    """每个 item：一个窗口的逐场 token 序列。

    返回 dict：
      numeric   FloatTensor [L, C]   归一化数值通道（nan 已填 0）
      nan_mask  BoolTensor  [L, C]   原始缺失位置（重建 loss 不计）
      surface   LongTensor  [L]
      tier      LongTensor  [L]
      cluster   int                  窗口所属 k-means 簇（无标签为 -1）
      player_id str（调试用，不进模型）
    """

    def __init__(
        self,
        split: str,
        window_size: int = 20,
        clusters: dict[str, int] | None = None,
        max_windows: int | None = None,
        windows_path: str | None = None,
    ):
        splits = load_splits()
        if split == "all":  # 导出/可视化用：全部选手（统计检验仍按 split 分开做）
            keep_players = set().union(*splits.values())
        else:
            keep_players = set(splits[split])
        self.window_size = window_size
        self.chans = numeric_channels()
        self.scaler = load_token_scaler()

        win = pd.read_parquet(
            windows_path or STATE_WINDOWS_PARQUET,
            columns=["window_id", "player_id", "end_career_match_no"],
        )
        win = win[win["player_id"].astype(str).isin(keep_players)]
        if max_windows is not None:
            win = win.sample(n=min(max_windows, len(win)), random_state=0)
        self.windows = win.reset_index(drop=True)

        pm = pd.read_parquet(PLAYER_MATCHES_PARQUET)
        pm = pm[pm["player_id"].astype(str).isin(keep_players)].copy()
        pm["opp_rank_log1p"] = np.log1p(pm["opp_rank"].astype("float64"))
        pm["is_best_of_5"] = (pm["best_of"] == 5).astype("float64")
        pm["surface_idx"] = pm["surface"].map(
            lambda s: SURFACE_VOCAB.index(s) if s in SURFACE_VOCAB else len(SURFACE_VOCAB) - 1
        )
        pm["tier_idx"] = pm["tier"].map(
            lambda t: TIER_VOCAB.index(t) if t in TIER_VOCAB else len(TIER_VOCAB) - 1
        )
        # 归一化（按该 token 所属 tour）
        for c in self.chans:
            pm[c] = pm[c].astype("float64")
        for tour, params in self.scaler["params"].items():
            idx = pm.index[pm["tour"] == tour]
            if len(idx) == 0:
                continue
            mat = pm.loc[idx, self.chans].to_numpy(dtype="float64")
            mu = np.array([params[c]["mean"] for c in self.chans])
            sd = np.array([params[c]["std"] for c in self.chans])
            pm.loc[idx, self.chans] = (mat - mu) / sd
        # 对手身份索引（v4 对手感知预训练；词表缺失时全 0=OOV，向后兼容）
        self._opp_vocab: dict[str, int] = {}
        if OPP_VOCAB_JSON.exists():
            self._opp_vocab = json.loads(
                OPP_VOCAB_JSON.read_text())["vocab"]
        pm["opp_idx"] = pm["opp_id"].astype(str).map(self._opp_vocab).fillna(0).astype("int64")
        pm = pm.sort_values(["player_id", "career_match_no"], kind="mergesort")
        # player_id -> DataFrame，按 career_match_no 索引切片
        self._by_player = {
            str(pid): g.set_index("career_match_no", drop=False)
            for pid, g in pm.groupby("player_id", sort=False)
        }
        self.clusters = clusters or {}

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> dict:
        w = self.windows.iloc[i]
        pid = str(w["player_id"])
        end = int(w["end_career_match_no"])
        g = self._by_player[pid]
        # 窗口 = career_match_no 最大的 window_size 场（end 及之前，处理缺号）；
        # 生涯早期不足 window_size 场时左 padding（v6 变长窗口）
        seq = g.loc[:end].tail(self.window_size)
        n = len(seq)
        num = seq[self.chans].to_numpy(dtype="float32")
        nan_mask = np.isnan(num)
        num = np.where(nan_mask, 0.0, num)
        surf = seq["surface_idx"].to_numpy(dtype="int64")
        tier = seq["tier_idx"].to_numpy(dtype="int64")
        opp = seq["opp_idx"].to_numpy(dtype="int64")
        if n < self.window_size:
            p = self.window_size - n
            num = np.vstack([np.zeros((p, num.shape[1]), dtype="float32"), num])
            nan_mask = np.vstack(
                [np.ones((p, nan_mask.shape[1]), dtype=bool), nan_mask])
            surf = np.concatenate([np.zeros(p, dtype="int64"), surf])
            tier = np.concatenate([np.zeros(p, dtype="int64"), tier])
            opp = np.concatenate([np.zeros(p, dtype="int64"), opp])
            pad_mask = np.concatenate([np.ones(p, dtype=bool),
                                       np.zeros(n, dtype=bool)])
        else:
            pad_mask = np.zeros(self.window_size, dtype=bool)
        return {
            "numeric": torch.from_numpy(num.copy()),
            "nan_mask": torch.from_numpy(nan_mask.copy()),
            "surface": torch.from_numpy(surf.copy()),
            "tier": torch.from_numpy(tier.copy()),
            "opp_idx": torch.from_numpy(opp.copy()),
            "pad_mask": torch.from_numpy(pad_mask.copy()),
            "cluster": self.clusters.get(str(w["window_id"]), -1),
            "player_id": pid,
        }


def collate(batch: list[dict]) -> dict:
    """窗口样本定长（不足已左 padding），直接 stack。"""
    return {
        "numeric": torch.stack([b["numeric"] for b in batch]),
        "nan_mask": torch.stack([b["nan_mask"] for b in batch]),
        "surface": torch.stack([b["surface"] for b in batch]),
        "tier": torch.stack([b["tier"] for b in batch]),
        "opp_idx": torch.stack([b["opp_idx"] for b in batch]),
        "pad_mask": torch.stack([b["pad_mask"] for b in batch]),
        "cluster": torch.tensor([b["cluster"] for b in batch], dtype=torch.long),
        "player_id": [b["player_id"] for b in batch],
    }
