"""Fig 7 / T5 微调版：端到端微调 v2 基座做单场比赛胜负预测。

与 fig7_t5.py（冻结 state + LR）的差异：
- 每场 ok 比赛取 A/B 各自赛前最后一个 state 窗口的**原始 token 序列**（20 场），
  过基座（解冻档位同 T1 主配置 last2）得到 S_A、S_B；
- 特征 = [LayerNorm(S_A - S_B), 标准化(elo_diff, h2h×5, ctx)]，线性头，BCE；
- 时间切分 train<=2021 / val=2022（early stop）/ test>=2023，仅用 ok 比赛；
- 主指标 soft AUC（tau=0.1，20 万对，seed=0），对照同脚本内冻结 LR 基线。

用法：
  python -m careertraj.experiments.fig7_t5_finetune --mode last2
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..dataset import WindowTokenDataset
from ..embed import build_model
from ..paths import (PLAYER_MATCHES_PARQUET, PROCESSED_DIR, RESULTS_DIR,
                     STATE_WINDOWS_PARQUET, TABLES_DIR)
from .fig6_t1_finetune import set_trainable
from .fig7_t5 import H2H_COLS

log = logging.getLogger("fig7_t5_finetune")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v2_best.pt"


def surface_elo_diff(matches: pd.DataFrame) -> np.ndarray:
    """A/B 定向的场地 Elo 差（elo_surf 初始 1500，缺失按 1500 计）。"""
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=[
        "player_id", "opp_id", "date", "tourney_id", "won",
        "elo_surf", "opp_elo_surf"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm["opp_id"] = pm["opp_id"].astype(str)
    pm["date"] = pd.to_datetime(pm["date"])
    w = pm[pm["won"] == 1][["player_id", "opp_id", "date", "tourney_id",
                            "elo_surf", "opp_elo_surf"]]
    w = w.drop_duplicates(subset=["player_id", "opp_id", "date", "tourney_id"],
                          keep="first")
    m = matches.copy()
    m["winner"] = np.where(m["A_won"] == 1, m["A"], m["B"])
    m["loser"] = np.where(m["A_won"] == 1, m["B"], m["A"])
    m = m.merge(w, left_on=["winner", "loser", "date", "tourney_id"],
                right_on=["player_id", "opp_id", "date", "tourney_id"],
                how="left")
    assert len(m) == len(matches), f"merge 扇出: {len(m)} vs {len(matches)}"
    win_s = m["elo_surf"].fillna(1500).to_numpy()
    los_s = m["opp_elo_surf"].fillna(1500).to_numpy()
    a_won = matches["A_won"].to_numpy() == 1
    surfA = np.where(a_won, win_s, los_s)
    surfB = np.where(a_won, los_s, win_s)
    return (surfA - surfB).astype(np.float32)


def soft_auc(y, p, tau=0.1, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.where(y == 1)[0]
    N = np.where(y == 0)[0]
    i = rng.choice(P, n)
    j = rng.choice(N, n)
    return float(np.mean(1 / (1 + np.exp(-(p[i] - p[j]) / tau))))


def build_match_windows(matches, ok, window_size):
    """每场 ok 比赛 -> A/B 赛前最后窗口的 token 张量（唯一窗口只取一次）。

    返回 dict: slotA/slotB [N] int64（唯一窗口槽位），numeric [U,L,C]、
    surface/tier [U,L]，以及 matches 对应的 extra 特征矩阵。
    """
    windows_path = str(STATE_WINDOWS_PARQUET.with_name("state_windows_2005.parquet"))
    ds = WindowTokenDataset("all", window_size, clusters=None,
                            windows_path=windows_path)
    win = ds.windows.reset_index()  # 'index' = dataset 行号（与 embeddings meta 对齐）
    by_player = {}
    for pid, g in win.groupby("player_id"):
        g = g.sort_values("end_career_match_no")
        by_player[str(pid)] = (g["end_career_match_no"].to_numpy(),
                               g["index"].to_numpy())

    n = len(matches)
    idxA = np.full(n, -1, dtype=np.int64)
    idxB = np.full(n, -1, dtype=np.int64)
    A = matches["A"].to_numpy()
    B = matches["B"].to_numpy()
    kA = matches["kA"].to_numpy()
    kB = matches["kB"].to_numpy()
    for i in np.where(ok)[0]:
        for pid, k, out in ((A[i], kA[i], idxA), (B[i], kB[i], idxB)):
            ent = by_player.get(str(pid))
            if ent is None or np.isnan(k):
                continue
            ends, rows = ent
            j = int(np.searchsorted(ends, int(k) - 1, side="right")) - 1
            if j >= 0:
                out[i] = rows[j]
    assert (idxA[ok] >= 0).all() and (idxB[ok] >= 0).all(), "ok 比赛必须都有赛前窗口"

    uniq = np.unique(np.concatenate([idxA[ok], idxB[ok]]))
    log.info("unique windows needed: %d / %d", len(uniq), len(ds))
    slot_of = {int(w): s for s, w in enumerate(uniq)}
    sample = ds[int(uniq[0])]
    L, C = sample["numeric"].shape
    numeric = torch.zeros(len(uniq), L, C)
    surface = torch.zeros(len(uniq), L, dtype=torch.long)
    tier = torch.zeros(len(uniq), L, dtype=torch.long)
    pad = torch.zeros(len(uniq), L, dtype=torch.bool)
    for s, w in enumerate(uniq):
        it = ds[int(w)]
        numeric[s] = it["numeric"]
        surface[s] = it["surface"]
        tier[s] = it["tier"]
        pad[s] = it.get("pad_mask", torch.zeros(L, dtype=torch.bool))
        if s % 5000 == 0:
            log.info("  extract %d/%d", s, len(uniq))
    slotA = torch.from_numpy(np.array([slot_of.get(int(w), -1) for w in idxA]))
    slotB = torch.from_numpy(np.array([slot_of.get(int(w), -1) for w in idxB]))
    return {"slotA": slotA, "slotB": slotB, "numeric": numeric,
            "surface": surface, "tier": tier, "pad": pad}


class MatchHead(nn.Module):
    """[LayerNorm(D), 标准化 extra] -> logit。线性头，对齐冻结版 LR 容量。"""

    def __init__(self, d_model: int, n_extra: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model + n_extra, 1)

    def forward(self, D, extra):
        return self.out(torch.cat([self.norm(D), extra], dim=1)).squeeze(-1)


@torch.no_grad()
def predict(model, head, mw, extra, idx, device, bs=512):
    model.eval(); head.eval()
    outs = []
    for s in range(0, len(idx), bs):
        sel = idx[s:s + bs]
        slots = torch.cat([mw["slotA"][sel], mw["slotB"][sel]])  # CPU 索引
        mkw = {}
        if hasattr(model, "decay_theta"):
            mkw["pad_mask"] = mw["pad"][slots].to(device)
        out = model(mw["numeric"][slots].to(device),
                    mw["surface"][slots].to(device),
                    mw["tier"][slots].to(device), **mkw)
        S = out["state"]
        logits = head(S[:len(sel)] - S[len(sel):], extra[sel].to(device))
        outs.append(logits)
    return torch.cat(outs)


def metrics_row(y, p, tag):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {f"{tag}_soft_auc": soft_auc(y, p),
            f"{tag}_auc": float(roc_auc_score(y, p)),
            f"{tag}_logloss": float(log_loss(y, p)),
            f"{tag}_brier": float(brier_score_loss(y, p)),
            f"{tag}_acc": float(((p > 0.5).astype(int) == y).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="last2", choices=["freeze", "last2", "full"])
    ap.add_argument("--max-epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-base", type=float, default=1e-5)
    ap.add_argument("--swap-aug", type=int, default=1,
                    help="A/B 交换对称增强（0 关闭）")
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--out", default="fig7_t5_finetune.json")
    ap.add_argument("--smoke", action="store_true", help="小样本冒烟（2 epoch）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s | mode %s", device, args.mode)

    # ---- 数据 ----
    import os
    data_tag = os.environ.get("CAREERTRAJ_FIG7_TAG", "")
    states_tag = os.environ.get("CAREERTRAJ_FIG7_STATES", "")
    matches = pd.read_parquet(PROCESSED_DIR / f"fig7_t5_matches{data_tag}.parquet")
    z = np.load(PROCESSED_DIR / f"fig7_t5_cache{data_tag}.npz", allow_pickle=True)
    h2h_df = pd.DataFrame(z["h2h"], columns=H2H_COLS)
    # 交换增强用的"非填充"掩码（wr 三列：NaN=真缺失，不参与翻转）
    wr_valid = (~h2h_df[["h2h_wr", "h2h_surf_wr", "h2h_recent_wr"]].isna()).to_numpy()
    h2h = h2h_df.fillna(0.0).to_numpy()
    ok = np.load(PROCESSED_DIR / f"fig7_t5_states{states_tag}.npz")["ok"]
    y = matches["A_won"].to_numpy().astype(np.float32)
    year = matches["date"].dt.year.to_numpy()
    ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(float)
    ctx["is_bo5"] = (matches["best_of"] == 5).astype(float)
    log.info("compute surface elo diff ...")
    surf_diff = surface_elo_diff(matches)[:, None]
    # 列布局: 0 elo_diff | 1 surf_elo_diff | 2..6 h2h | 7.. ctx
    extra_raw = np.hstack([matches[["elo_diff"]].to_numpy(), surf_diff, h2h,
                           ctx.to_numpy()]).astype(np.float32)
    log.info("extra dim=%d (elo 2 + h2h %d + ctx %d)",
             extra_raw.shape[1], len(H2H_COLS), ctx.shape[1])

    tr = np.where(ok & (year <= 2021))[0]
    va = np.where(ok & (year == 2022))[0]
    te = np.where(ok & (year >= 2023))[0]
    if args.smoke:
        tr = tr[:2000]; va = va[:1000]
        args.max_epochs = 2
    log.info("train/val/test ok: %d/%d/%d", len(tr), len(va), len(te))

    # extra 标准化（train 统计，常数无梯度）
    mu = extra_raw[tr].mean(axis=0)
    sd = extra_raw[tr].std(axis=0)
    sd[sd < 1e-8] = 1.0
    extra = torch.from_numpy((extra_raw - mu) / sd)
    extra_raw_t = torch.from_numpy(extra_raw)
    mu_t = torch.from_numpy(mu)
    sd_t = torch.from_numpy(sd)
    wr_valid_t = torch.from_numpy(wr_valid)

    # ---- 冻结版基线（同口径，一次跑清） ----
    s = np.load(PROCESSED_DIR / f"fig7_t5_states{states_tag}.npz")
    D_fr = (s["SA"] - s["SB"]).astype(np.float32)
    F_fr = np.hstack([D_fr, extra_raw])
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000, C=0.1))
    clf.fit(F_fr[tr], y[tr])
    p_fr = clf.predict_proba(F_fr[te])[:, 1]
    res = {"n": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
           "mode": args.mode,
           "frozen_lr": metrics_row(y[te], p_fr, "p")}
    log.info("frozen LR | soft %.4f hard %.4f",
             res["frozen_lr"]["p_soft_auc"], res["frozen_lr"]["p_auc"])

    # ---- 微调 ----
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(ckpt, device)
    d_model = ckpt["cfg"]["model"]["d_model"]
    t0 = time.time()
    mw = build_match_windows(matches, ok, ckpt["cfg"]["data"]["window_size"])
    log.info("match-window index built in %.0fs", time.time() - t0)
    head = MatchHead(d_model, extra.shape[1]).to(device)

    set_trainable(model, args.mode)
    base_params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": head.parameters(), "lr": args.lr_head,
               "weight_decay": 1e-2}]
    if base_params:
        groups.append({"params": base_params,
                       "lr": args.lr_base if args.mode != "full" else 3e-6,
                       "weight_decay": 1e-2})
    opt = torch.optim.AdamW(groups)
    lossf = nn.BCEWithLogitsLoss()
    y_t = torch.from_numpy(y)

    rng = np.random.default_rng(0)
    best_soft, best_state, bad = -np.inf, None, 0
    for ep in range(args.max_epochs):
        model.train(); head.train()
        order = rng.permutation(tr)
        ep_loss, nb = 0.0, 0
        for s0 in range(0, len(order), args.bs):
            sel = order[s0:s0 + args.bs]
            sA = mw["slotA"][sel]
            sB = mw["slotB"][sel]
            lbl = y_t[sel]
            ex = extra_raw_t[sel].clone()
            if args.swap_aug:
                flip = torch.from_numpy(rng.random(len(sel)) < 0.5)
                sA, sB = torch.where(flip, sB, sA), torch.where(flip, sA, sB)
                lbl = torch.where(flip, 1.0 - lbl, lbl)
                ex[flip, 0] *= -1  # elo_diff
                ex[flip, 1] *= -1  # surf_elo_diff
                for j, c in enumerate((3, 4, 5)):  # h2h 三个 wr 列
                    v = wr_valid_t[sel][:, j] & flip
                    ex[v, c] = 1.0 - ex[v, c]
            slots = torch.cat([sA, sB])  # CPU 索引
            mkw = {}
            if hasattr(model, "decay_theta"):
                mkw["pad_mask"] = mw["pad"][slots].to(device)
            out = model(mw["numeric"][slots].to(device),
                        mw["surface"][slots].to(device),
                        mw["tier"][slots].to(device), **mkw)
            S = out["state"]
            logits = head(S[:len(sel)] - S[len(sel):],
                          ((ex - mu_t) / sd_t).to(device))
            loss = lossf(logits, lbl.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(head.parameters()) + base_params, 1.0)
            opt.step()
            ep_loss += float(loss); nb += 1
        p_va = torch.sigmoid(predict(model, head, mw, extra, va, device)).cpu().numpy()
        va_soft = soft_auc(y[va], p_va)
        va_ll = log_loss(y[va], np.clip(p_va, 1e-7, 1 - 1e-7))
        log.info("ep%d | loss %.4f | val soft %.4f logloss %.4f | %.0fs",
                 ep, ep_loss / max(nb, 1), va_soft, va_ll, time.time() - t0)
        if va_soft > best_soft:
            best_soft, bad = va_soft, 0
            best_state = (copy.deepcopy(model.state_dict()),
                          copy.deepcopy(head.state_dict()))
        else:
            bad += 1
            if bad >= args.patience:
                log.info("early stop at ep%d", ep)
                break
    if best_state is not None:
        model.load_state_dict(best_state[0]); head.load_state_dict(best_state[1])

    p_te = torch.sigmoid(predict(model, head, mw, extra, te, device)).cpu().numpy()
    res["finetune"] = {"best_val_soft_auc": best_soft,
                       **metrics_row(y[te], p_te, "p")}
    log.info("== finetune %s | test soft %.4f hard %.4f (frozen %.4f) ==",
             args.mode, res["finetune"]["p_soft_auc"], res["finetune"]["p_auc"],
             res["frozen_lr"]["p_soft_auc"])

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / args.out).write_text(json.dumps(res, indent=1))
    np.savez_compressed(TABLES_DIR / (args.out.replace(".json", "_preds.npz")),
                        y=y[te], p_finetune=p_te, p_frozen=p_fr)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
