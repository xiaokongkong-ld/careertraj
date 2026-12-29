"""v19 机制分析：低秩证据 + 动静分解 + 双时钟亚组 + 轨迹可视化。

产出（results/figures/mechanism/）：
  m1_variance_capture.png   学到的子空间 vs 随机子空间的状态变化方差捕获率
  m2_decomposition.png      身份/动态子空间的球员内-间方差比
  m3_dualclock_subgroup.png 双时钟 vs 单时钟：按日历间隔分组的预测误差
  m4_trajectories.png       名将在 z 空间的生涯轨迹（PCA 2D）
  m5_rollout.png            预测器逐步外推 vs 真实轨迹
  mechanism_summary.json    全部数值
"""
from __future__ import annotations

import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..paths import PROJECT_ROOT, RESULTS_DIR
from ..pretrain_v11 import build_model
from ..pretrain_v18 import DualClockPairDataset, collate_dual

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

PROC = PROJECT_ROOT / "data" / "processed"
FIGD = RESULTS_DIR / "figures" / "mechanism"
FIGD.mkdir(parents=True, exist_ok=True)

CKPT_DUAL = RESULTS_DIR / "checkpoints" / "pretrain_v19_lr64_main_best.pt"
CKPT_SC = RESULTS_DIR / "checkpoints" / "pretrain_v19_lr64sc_main_best.pt"
GRID_X = PROC / "grid_states_pretrain_v19_lr64_main_best.npy"
GRID_META = PROC / "grid_states_pretrain_v19_lr64_main_best_meta.parquet"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
R = 64
PLAYERS = ["Roger Federer", "Rafael Nadal", "Novak Djokovic",
           "Andy Murray", "Carlos Alcaraz", "Iga Swiatek"]


def make_mlp(r: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(r, 256), nn.GELU(),
        nn.Linear(256, 256), nn.GELU(),
        nn.Linear(256, r))


class DualHead(nn.Module):
    def __init__(self, sd, r=R):
        super().__init__()
        self.proj = nn.Parameter(sd["proj"].clone(), requires_grad=False)
        self.um = make_mlp(r); self.um.load_state_dict(
            {k[len("um."):]: v for k, v in sd.items() if k.startswith("um.")})
        self.ud = make_mlp(r); self.ud.load_state_dict(
            {k[len("ud."):]: v for k, v in sd.items() if k.startswith("ud.")})

    def forward(self, s, dm, dd, dual=True):
        z = s @ self.proj.T
        out = z + dm.unsqueeze(-1) / 60.0 * self.um(z)
        if dual:
            out = out + dd.unsqueeze(-1) / 180.0 * self.ud(z)
        return out


def load_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    enc = build_model(ck["cfg"], DEVICE)
    enc.load_state_dict(ck["model"]); enc.eval()
    head = DualHead(ck["predictor"]).to(DEVICE).eval()
    return enc, head


def encoder_states(enc, dl):
    outs, dms, dds, zs_t = [], [], [], []
    with torch.no_grad():
        for cur, tgt, deltas in dl:
            so = enc(cur["numeric"].to(DEVICE), cur["surface"].to(DEVICE),
                     cur["tier"].to(DEVICE),
                     pad_mask=cur["pad_mask"].to(DEVICE))["state"]
            st = enc(tgt["numeric"].to(DEVICE), tgt["surface"].to(DEVICE),
                     tgt["tier"].to(DEVICE),
                     pad_mask=tgt["pad_mask"].to(DEVICE))["state"]
            outs.append(so.cpu()); zs_t.append(st.cpu())
            dms.append(deltas[:, 0].float()); dds.append(deltas[:, 1].float())
    return torch.cat(outs), torch.cat(zs_t), torch.cat(dms), torch.cat(dds)


def pair_err(head, so, st, dm, dd, dual):
    errs = []
    with torch.no_grad():
        for i in range(0, len(so), 512):
            s = so[i:i + 512].to(DEVICE)
            pred = head(s, dm[i:i + 512].to(DEVICE), dd[i:i + 512].to(DEVICE), dual)
            zt = st[i:i + 512].to(DEVICE) @ head.proj.T
            e = F.mse_loss(F.normalize(pred, dim=-1), F.normalize(zt, dim=-1),
                           reduction="none").mean(-1)
            errs.append(e.cpu())
    return torch.cat(errs).numpy()


def main():
    rng = np.random.default_rng(0)
    summary = {}

    # ---------- 数据：网格状态 ----------
    X = np.load(GRID_X).astype(np.float32)
    meta = pd.read_parquet(GRID_META)
    ck = torch.load(CKPT_DUAL, map_location="cpu", weights_only=False)
    P = ck["predictor"]["proj"].numpy()          # [64, 512]
    enc_d, head_d = load_model(CKPT_DUAL)
    _, head_s = load_model(CKPT_SC)
    log.info("grid states %s | P %s", X.shape, P.shape)

    Z = X @ P.T                                   # [N, 64]
    R_id = X - Z @ P                              # 身份残差

    # ---------- M1：变化方差捕获率 ----------
    same = meta["player_id"].values
    nxt = np.r_[same[1:] == same[:-1], False]
    gap = meta["end_career_match_no"].diff().shift(-1).values
    valid = nxt & (gap == 10)
    dS = X[1:][valid[:-1]] - X[:-1][valid[:-1]]
    idx = rng.choice(len(dS), size=min(20000, len(dS)), replace=False)
    dS = dS[idx]
    cap_learned = float(np.mean(((dS @ P.T) ** 2).sum(1) / (dS ** 2).sum(1)))
    caps_rand = []
    for _ in range(20):
        Q, _ = np.linalg.qr(rng.standard_normal((512, R)))
        Pr = Q.T
        caps_rand.append(float(np.mean(((dS @ Pr.T) ** 2).sum(1) / (dS ** 2).sum(1))))
    summary["m1"] = {"learned": cap_learned,
                     "random_mean": float(np.mean(caps_rand)),
                     "random_std": float(np.std(caps_rand)),
                     "n_deltas": int(len(dS))}
    log.info("M1 方差捕获: learned %.3f vs random %.3f+-%.3f",
             cap_learned, np.mean(caps_rand), np.std(caps_rand))

    # ---------- M2：动静分解（逐维 within/between 中位数） ----------
    pid = meta["player_id"].values

    def wb_perdim(M):
        d = pd.DataFrame(M); d["pid"] = pid
        w = d.groupby("pid").var().mean().values          # 逐维球员内方差
        b = d.groupby("pid").mean().var().values          # 逐维球员间方差
        return float(np.median(w)), float(np.median(b)), float(np.median(w / (b + 1e-12)))

    w_dyn, b_dyn, r_dyn = wb_perdim(Z)
    w_id, b_id, r_id = wb_perdim(R_id)
    summary["m2"] = {"dyn_within": w_dyn, "dyn_between": b_dyn, "dyn_ratio": r_dyn,
                     "id_within": w_id, "id_between": b_id, "id_ratio": r_id}
    log.info("M2 动态子空间 ratio=%.3f | 身份残差 ratio=%.3f", r_dyn, r_id)

    # ---------- M3：双时钟亚组（各用各的编码器） ----------
    enc_s, _ = load_model(CKPT_SC)
    ds_va = DualClockPairDataset("val", 60, fixed_delta=60)
    dl = DataLoader(ds_va, batch_size=256, shuffle=False, collate_fn=collate_dual)
    so, st, dm, dd = encoder_states(enc_d, dl)
    err_dual = pair_err(head_d, so, st, dm, dd, True)
    so2, st2, _, _ = encoder_states(enc_s, dl)
    err_sc = pair_err(head_s, so2, st2, dm, dd, False)
    dd_np = dd.numpy()
    sub = {}
    for name, m in [("90-150d", (dd_np > 90) & (dd_np <= 150)),
                    ("150-250d", (dd_np > 150) & (dd_np <= 250)),
                    ("250-400d", (dd_np > 250) & (dd_np <= 400)),
                    (">400d", dd_np > 400)]:
        sub[name] = {"n": int(m.sum()),
                     "dual": float(err_dual[m].mean()) if m.any() else None,
                     "single": float(err_sc[m].mean()) if m.any() else None,
                     "win_rate_dual": float((err_dual[m] < err_sc[m]).mean()) if m.any() else None}
    summary["m3"] = sub
    log.info("M3 亚组: %s", json.dumps(sub))

    # ---------- M4：速度场范数 + 名将轨迹 ----------
    with torch.no_grad():
        zs = torch.tensor(Z[:5000]).to(DEVICE)
        um_n = head_d.um(zs).norm(dim=-1).cpu().numpy()
        ud_n = head_d.ud(zs).norm(dim=-1).cpu().numpy()
    summary["m4"] = {"um_norm_mean": float(um_n.mean()), "um_norm_std": float(um_n.std()),
                     "ud_norm_mean": float(ud_n.mean()), "ud_norm_std": float(ud_n.std()),
                     "ud_over_um": float(ud_n.mean() / max(um_n.mean(), 1e-9))}

    matches = pd.read_parquet(PROC / "player_matches_v2.parquet",
                              columns=["player_id", "player_name", "date", "career_match_no"])
    matches["player_id"] = matches["player_id"].astype(str)
    meta_pid_str = meta["player_id"].astype(str)
    zc = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(zc[::5], full_matrices=False)
    pc = zc @ Vt[:2].T
    expl = (S ** 2 / (S ** 2).sum())[:2]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, name in zip(axes.flat, PLAYERS):
        ids = matches.loc[matches["player_name"] == name, "player_id"].unique()
        if len(ids) == 0:
            ax.set_title(f"{name} (n/a)"); continue
        m = meta_pid_str.isin(ids).values
        if m.sum() < 5:
            ax.set_title(f"{name} (n={m.sum()})"); continue
        sc = ax.scatter(pc[m, 0], pc[m, 1], c=meta.loc[m, "end_career_match_no"],
                        cmap="viridis", s=8, alpha=0.8)
        ax.plot(pc[m, 0], pc[m, 1], lw=0.5, alpha=0.4, color="gray")
        ax.scatter(*pc[m][0], marker="o", s=60, facecolor="none", edgecolor="green", lw=2)
        ax.scatter(*pc[m][-1], marker="*", s=160, color="red")
        ax.set_title(name, fontsize=11)
        plt.colorbar(sc, ax=ax, label="career match #")
    fig.suptitle("Career trajectories in learned dynamic subspace (PCA of z, "
                 f"PC1 {expl[0]:.0%}, PC2 {expl[1]:.0%})", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGD / "m4_trajectories.png", dpi=160)
    plt.close(fig)

    # ---------- M5：逐步外推 vs 真实 ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, ["Carlos Alcaraz", "Iga Swiatek"]):
        ids = matches.loc[matches["player_name"] == name, "player_id"].unique()
        m = np.where(meta_pid_str.isin(ids).values)[0]
        if len(m) < 8:
            continue
        dates = matches[(matches["player_id"].isin(ids))].groupby("career_match_no")["date"].max()
        actual_idx = m[len(m) // 3:]
        preds = []
        with torch.no_grad():
            for j in range(len(actual_idx) - 1):
                c0 = meta["end_career_match_no"].iloc[actual_idx[j]]
                c1 = meta["end_career_match_no"].iloc[actual_idx[j + 1]]
                dmj = float(c1 - c0)
                dd0 = dates.get(int(c0), None); dd1 = dates.get(int(c1), None)
                ddj = float((dd1 - dd0).days) if dd0 is not None and dd1 is not None else dmj * 7.0
                s_j = torch.tensor(X[actual_idx[j]]).float().to(DEVICE)
                zp = head_d(s_j, torch.tensor([dmj]).to(DEVICE),
                            torch.tensor([ddj]).to(DEVICE), True)
                preds.append(zp.cpu().numpy().reshape(-1))
        pr = (np.stack(preds) - Z.mean(0)) @ Vt[:2].T
        nxt = pc[actual_idx[1:]]
        ax.plot(pc[actual_idx, 0], pc[actual_idx, 1], "o-", ms=4, lw=1, label="actual")
        ax.plot(pr[:, 0], pr[:, 1], "x", ms=5, label="one-step prediction")
        for j in range(0, len(pr), max(1, len(pr) // 12)):
            ax.annotate("", xy=(pr[j, 0], pr[j, 1]), xytext=(nxt[j, 0], nxt[j, 1]),
                        arrowprops=dict(arrowstyle="->", color="gray", lw=0.6, alpha=0.5))
        ax.set_title(name); ax.legend()
    fig.suptitle("One-step-ahead predictor vs actual trajectory (z-space PCA)")
    fig.tight_layout()
    fig.savefig(FIGD / "m5_rollout.png", dpi=160)
    plt.close(fig)

    # ---------- M1/M2/M3 图 ----------
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["learned P", "random"], [cap_learned, np.mean(caps_rand)],
           yerr=[0, np.std(caps_rand)], color=["#1f77b4", "#aaaaaa"], capsize=6)
    ax.set_ylabel("fraction of state-change variance captured")
    ax.set_title(f"64-dim subspace captures {cap_learned:.0%} of state change")
    fig.tight_layout(); fig.savefig(FIGD / "m1_variance_capture.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    x = np.arange(2); w = 0.35
    ax.bar(x - w / 2, [w_dyn, w_id], w, label="within-player var", color="#1f77b4")
    ax.bar(x + w / 2, [b_dyn, b_id], w, label="between-player var", color="#ff7f0e")
    ax.set_xticks(x, ["dynamic z (Ps)", "identity (I-PPᵀ)s"])
    ax.set_ylabel("variance (trace)"); ax.legend()
    ax.set_title("Static identity vs evolving state: variance decomposition")
    fig.tight_layout(); fig.savefig(FIGD / "m2_decomposition.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    groups = [k for k in sub if sub[k]["n"] > 0]
    x = np.arange(len(groups)); w = 0.35
    ax.bar(x - w / 2, [sub[g]["dual"] for g in groups], w, label="dual-clock", color="#1f77b4")
    ax.bar(x + w / 2, [sub[g]["single"] for g in groups], w, label="single-clock", color="#aaaaaa")
    for i, g in enumerate(groups):
        ax.text(i, max(sub[g]["dual"], sub[g]["single"]) * 1.02,
                f"n={sub[g]['n']}\nwin {sub[g]['win_rate_dual']:.0%}", ha="center", fontsize=8)
    ax.set_xticks(x, groups); ax.set_ylabel("pair prediction error")
    ax.legend(); ax.set_title("Predictor error by calendar gap (Δm=60)")
    fig.tight_layout(); fig.savefig(FIGD / "m3_dualclock_subgroup.png", dpi=160); plt.close(fig)

    with open(RESULTS_DIR / "tables" / "mechanism_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    log.info("saved -> %s + mechanism_summary.json", FIGD)


if __name__ == "__main__":
    main()
