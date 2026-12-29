"""共同尺度潜状态外推误差（审稿人要求的同尺度证据）。

协议：
  - 预训练 val 球员（1957 人，从未参与预训练）；
  - 网格状态（已导出，68,678 条，位置 60..1480 步长 10）；
  - 对每个 Δ∈{20,60,90,120}，收集 (s_k, s_{k+Δ}) 真实状态对；
  - 各臂预测完整 512 维状态，误差 = MSE(cosine 归一化后)，单位一致、跨臂可比：
      copy      : pred = s_t
      recon     : 仅重建臂，pred = s_t（其空间中的 copy）
      cond      : HorizonPredictor(s_t, Δ)（全 512 维，v13）
      undamped  : s[:384] 不动，s[384:] = s + Δ̃v + ½Δ̃²a（v14_dyn2）
      damped    : s[:384] 不动，s[384:] = s + Δ̃v + (1-e^{-γΔ̃²})a（v16，主模型）
  - 同时报告各臂自身空间中的 copy 误差作参照，以及 arm/copy 比值
    （比值 = 相对"什么都不做"的改进倍数，跨空间可比）。
输出 results/tables/fig_latent_common_v17.json
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from careertraj.paths import PROCESSED_DIR, TABLES_DIR  # noqa: E402

log = logging.getLogger("fig_latent_common")
CKPT_DIR = Path(__file__).resolve().parents[3] / "results" / "checkpoints"
DELTAS = [20, 60, 90, 120]
DELTA_SCALE = 60.0
DYN = 128
MAX_PAIRS_PER_DELTA = 20000


class DampedDriftPredictor(nn.Module):
    def __init__(self, d=DYN, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * d))
        self.log_gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x, deltas):
        v, a = self.net(x).chunk(2, dim=-1)
        dn = deltas.float().unsqueeze(-1) / DELTA_SCALE
        gamma = self.log_gamma.exp().clamp(max=20.0)
        return x + dn * v + (1.0 - torch.exp(-gamma * dn * dn)) * a


class FirstOrderPredictor(nn.Module):
    """v17：s_dyn(t+Δ) = s_dyn + Δ̃·v（一阶速度臂）。"""

    def __init__(self, d=DYN, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d))
        self.log_gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x, deltas):
        v = self.net(x)
        dn = deltas.float().unsqueeze(-1) / 60.0
        return x + dn * v


class UndampedDriftPredictor(nn.Module):
    def __init__(self, d=512, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * d))

    def forward(self, x, deltas):
        v, a = self.net(x).chunk(2, dim=-1)
        dn = deltas.float().unsqueeze(-1) / DELTA_SCALE
        return x + dn * v + 0.5 * dn * dn * a


class CondPredictor(nn.Module):
    def __init__(self, d=512, hidden=512, d_emb=64, delta_min=10):
        super().__init__()
        self.delta_min = delta_min
        self.emb = nn.Embedding(23, d_emb)
        self.net = nn.Sequential(
            nn.Linear(d + d_emb, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d))

    def forward(self, x, deltas):
        idx = ((deltas - self.delta_min) // 5).clamp(0, self.emb.num_embeddings - 1)
        return self.net(torch.cat([x, self.emb(idx)], dim=-1))


def load_grid(tag):
    X = np.load(PROCESSED_DIR / f"grid_states_{tag}.npy", mmap_mode="r")
    meta = pd.read_parquet(PROCESSED_DIR / f"grid_states_{tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    return X, meta


def build_pairs(meta, val_players, delta):
    """返回 (anchor_row_idx, target_row_idx)，限 val 球员。"""
    m = meta[meta["player_id"].isin(val_players)]
    pos = {}
    for i, (p, k) in enumerate(zip(m["player_id"].to_numpy(),
                                   m["end_career_match_no"].to_numpy())):
        pos[(p, int(k))] = i
    a_idx, t_idx = [], []
    ks = sorted(m["end_career_match_no"].unique())
    for (p, k), i in pos.items():
        j = pos.get((p, k + delta))
        if j is not None:
            a_idx.append(i)
            t_idx.append(j)
    return np.array(a_idx), np.array(t_idx)


def nmse(pred, target):
    p = F.normalize(pred, dim=-1)
    t = F.normalize(target, dim=-1)
    return float(F.mse_loss(p, t))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sp = json.loads((PROCESSED_DIR / "splits_v2.json").read_text())
    val_players = set(sp["players"]["val"])

    arms = {
        "copy": "pretrain_v16_dyn_t2021_best",      # 主模型空间中的 copy
        "recon": "pretrain_v16_recon_t2021_best",   # 仅重建空间中的 copy
        "cond": "pretrain_v13_cond_t2021_best",
        "undamped": "pretrain_v14_dyn2_t2021_best",
        "damped": "pretrain_v16_dyn_t2021_best",
        "first": "pretrain_v17_first_t2021_best",
    }
    predictors = {}
    for name, ck in [("cond", ("pretrain_v13_cond_t2021_best", CondPredictor())),
                     ("undamped", ("pretrain_v14_dyn2_t2021_best", UndampedDriftPredictor())),
                     ("damped", ("pretrain_v16_dyn_t2021_best", DampedDriftPredictor())),
                     ("first", ("pretrain_v17_first_t2021_best", FirstOrderPredictor()))]:
        state = torch.load(CKPT_DIR / f"{ck[0]}.pt", map_location="cpu",
                           weights_only=False)["predictor"]
        ck[1].load_state_dict(state)
        ck[1].eval()
        predictors[name] = ck[1]
    log.info("predictors loaded; damped gamma=%.3f",
             float(predictors["damped"].log_gamma.exp()))

    grids = {name: load_grid(tag) for name, tag in arms.items()}
    out = {"deltas": DELTAS, "n_pairs": {}, "err": {}, "ratio_to_copy": {}}

    for delta in DELTAS:
        err = {}
        for name, (X, meta) in grids.items():
            a_idx, t_idx = build_pairs(meta, val_players, delta)
            if len(a_idx) > MAX_PAIRS_PER_DELTA:
                sel = np.random.default_rng(0).choice(
                    len(a_idx), MAX_PAIRS_PER_DELTA, replace=False)
                a_idx, t_idx = a_idx[sel], t_idx[sel]
            if name in ("copy", "recon") and (name, delta) != ("copy", delta):
                pass  # 每个空间各自算 copy
            s0 = torch.from_numpy(np.asarray(X[a_idx])).float()
            s1 = torch.from_numpy(np.asarray(X[t_idx])).float()
            with torch.no_grad():
                if name in ("copy", "recon"):
                    pred = s0
                elif name == "cond":
                    pred = predictors["cond"](
                        s0, torch.full((len(s0),), delta))
                elif name == "undamped":  # 子空间拆分前架构：全 512 维外推
                    pred = predictors["undamped"](
                        s0, torch.full((len(s0),), delta))
                else:  # damped/first：静态 384 维照搬，动态 128 维外推
                    d = predictors[name](
                        s0[:, -DYN:], torch.full((len(s0),), delta))
                    pred = torch.cat([s0[:, :-DYN], d], dim=-1)
                e = nmse(pred, s1)
                # 动态子空间单列（全维外推的臂取其后 128 维切面作参照）
                e_dyn = nmse(pred[:, -DYN:], s1[:, -DYN:])
            err[name] = {"full": e, "dyn": e_dyn, "n": int(len(a_idx))}
            log.info("Δ=%3d %-8s err512=%.5f err_dyn=%.5f (n=%d)",
                     delta, name, e, e_dyn, len(a_idx))
        out["n_pairs"][str(delta)] = err["damped"]["n"]
        out["err"][str(delta)] = {k: {"full": v["full"], "dyn": v["dyn"]}
                                  for k, v in err.items()}
        out["ratio_to_copy"][str(delta)] = {
            k: v["full"] / err["copy"]["full"] for k, v in err.items()}
        # 各空间自身 copy 参照
        out["err"][str(delta)]["copy_in_recon_space"] = {
            "full": err["recon"]["full"], "dyn": err["recon"]["dyn"]}

    (TABLES_DIR / "fig_latent_common_v17.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig_latent_common_v17.json")
    print("\n=== 共同尺度潜状态误差（val 球员，cosine 归一化 MSE）===")
    for delta in DELTAS:
        row = out["err"][str(delta)]
        print(f"Δ={delta:3d} | copy {row['copy']['full']:.4f} | "
              f"recon-copy {row['recon']['full']:.4f} | "
              f"cond {row['cond']['full']:.4f} | "
              f"undamped {row['undamped']['full']:.4f} | "
              f"damped {row['damped']['full']:.4f} | "
              f"比值 damped/undamped = {row['damped']['full']/max(row['undamped']['full'],1e-9):.3f}")


if __name__ == "__main__":
    main()
