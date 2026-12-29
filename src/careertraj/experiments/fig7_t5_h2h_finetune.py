"""T5-H2H-FT：交手史记忆 + 端到端微调的单场胜负预测（零评分输入）。

设计（用户思路）：预测 A vs B（时刻 t）时，除双方赛前 50 场窗口状态差
（骨干可微调）外，把两人全部历史交手逐一表示为"该次交手前双方状态嵌入差"
（冻结短回望嵌入，同一 v11 基座），附带该次交手的结果特征（A 是否赢、
盘分差、局分差、是否同场地、log 距今），经投影 + 可学习 query 注意力池化
成 H2H 记忆向量，与当前状态差拼接进线性头。

与 fig7_t5_h2hseq.py 的区别：那里是冻结特征 + LR 探针（阴性已弃）；
这里骨干 last2 解冻端到端训练，H2H 记忆由注意力池化而非固定衰减。

用法：
  python -m careertraj.experiments.fig7_t5_h2h_finetune --mode last2
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from ..dataset import WindowTokenDataset
from ..embed import build_model
from ..paths import PROCESSED_DIR, PLAYER_MATCHES_PARQUET, RESULTS_DIR, TABLES_DIR
from .fig6_t1_finetune import set_trainable
from .fig7_t5 import H2H_COLS

log = logging.getLogger("fig7_t5_h2h_finetune")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v11_best.pt"
WINDOWS_N50 = PROCESSED_DIR / "fig7_t5_shortlook_windows_pretrain_v11_best_n50.parquet"
WINDOW_SIZE = 50
MAX_H2H = 5          # 最多取最近 5 次交手
HFEAT_DIM = 5        # a_won, set_diff, game_diff, same_surface, log_days
EMB_STEM = "pretrain_v11_best"
EMB_N = 10           # 历史交手用 10 场短回望嵌入


def build_match_windows(matches, window_size=WINDOW_SIZE):
    ds = WindowTokenDataset("all", window_size, clusters=None,
                            windows_path=str(WINDOWS_N50))
    win = ds.windows.reset_index()
    by_player = {}
    for pid, g in win.groupby("player_id"):
        g = g.sort_values("end_career_match_no")
        by_player[str(pid)] = (g["end_career_match_no"].to_numpy(),
                               g["index"].to_numpy())
    n = len(matches)
    idxA = np.full(n, -1, dtype=np.int64)
    idxB = np.full(n, -1, dtype=np.int64)
    A = matches["A"].to_numpy(); B = matches["B"].to_numpy()
    kA = matches["kA"].to_numpy(); kB = matches["kB"].to_numpy()
    for i in range(n):
        for pid, k, out in ((A[i], kA[i], idxA), (B[i], kB[i], idxB)):
            ent = by_player.get(str(pid))
            if ent is None or np.isnan(k):
                continue
            ends, rows = ent
            j = int(np.searchsorted(ends, int(k) - 1, side="right")) - 1
            if j >= 0:
                out[i] = rows[j]
    has = (idxA >= 0) & (idxB >= 0)
    uniq = np.unique(np.concatenate([idxA[has], idxB[has]]))
    slot_of = {int(w): s for s, w in enumerate(uniq)}
    sample = ds[int(uniq[0])]
    L, C = sample["numeric"].shape
    numeric = torch.zeros(len(uniq), L, C)
    surface = torch.zeros(len(uniq), L, dtype=torch.long)
    tier = torch.zeros(len(uniq), L, dtype=torch.long)
    pad = torch.zeros(len(uniq), L, dtype=torch.bool)
    for s, w in enumerate(uniq):
        it = ds[int(w)]
        numeric[s] = it["numeric"]; surface[s] = it["surface"]
        tier[s] = it["tier"]
        pad[s] = it.get("pad_mask", torch.zeros(L, dtype=torch.bool))
        if s % 20000 == 0:
            log.info("  extract %d/%d", s, len(uniq))
    slotA = torch.from_numpy(np.array([slot_of.get(int(w), -1) for w in idxA]))
    slotB = torch.from_numpy(np.array([slot_of.get(int(w), -1) for w in idxB]))
    return {"slotA": slotA, "slotB": slotB, "numeric": numeric,
            "surface": surface, "tier": tier, "pad": pad}, has


def build_h2h_memory_index(matches):
    """每场目标比赛 -> 最近 MAX_H2H 次历史交手的 (嵌入行, 朝向, 特征)。

    返回 hrow (nM,K) int64(-1 pad), hsign (nM,K) float32(±1),
    hfeat (nM,K,HFEAT_DIM) float32, hcnt (nM,) int64。
    """
    meta = pd.read_parquet(
        PROCESSED_DIR / f"fig7_t5_shortlook_{EMB_STEM}_n{EMB_N}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    key2row = {(p, int(e)): i for i, (p, e) in
               enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}

    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=[
        "player_id", "opp_id", "date", "tourney_id", "career_match_no", "won",
        "sets_won", "sets_lost", "games_won", "games_lost", "surface"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm["opp_id"] = pm["opp_id"].astype(str)
    pm["date"] = pd.to_datetime(pm["date"])
    w = pm[pm["won"] == 1].copy()
    mirror = pm[["player_id", "opp_id", "date", "tourney_id", "career_match_no"]]
    mirror = mirror.rename(columns={"player_id": "opp_id", "opp_id": "player_id",
                                    "career_match_no": "opp_career_match_no"})
    w = w.merge(mirror, on=["player_id", "opp_id", "date", "tourney_id"], how="left")

    h2h_idx: dict[tuple, list] = defaultdict(list)
    for r in w.itertuples(index=False):
        a, b = sorted([r.player_id, r.opp_id])
        h2h_idx[(a, b)].append((
            r.date, r.player_id, int(r.career_match_no),
            int(r.opp_career_match_no),
            int(r.sets_won) - int(r.sets_lost),
            int(r.games_won) - int(r.games_lost), r.surface))
    for v in h2h_idx.values():
        v.sort(key=lambda t: t[0])

    nM = len(matches)
    hrow = np.full((nM, MAX_H2H), -1, dtype=np.int64)
    hrow_b = np.full((nM, MAX_H2H), -1, dtype=np.int64)
    hsign = np.zeros((nM, MAX_H2H), dtype=np.float32)
    hfeat = np.zeros((nM, MAX_H2H, HFEAT_DIM), dtype=np.float32)
    hcnt = np.zeros(nM, dtype=np.int64)
    n_found = 0
    for i in range(nM):
        r = matches.iloc[i]
        pa, pb = r["A"], r["B"]
        a, b = sorted([pa, pb])
        hist = [m for m in h2h_idx.get((a, b), []) if m[0] < r["date"]]
        if not hist:
            continue
        hist = hist[-MAX_H2H:][::-1]
        j = 0
        for (dt, wid, kw, kl, sdiff, gdiff, surf) in hist:
            if wid == pa:      # A 赢了该次：差 = embA(kw-1) - embB(kl-1)
                ra = key2row.get((pa, kw - 1)); rb = key2row.get((pb, kl - 1))
                a_won, sgn = 1.0, 1.0
            else:              # B 赢了：差 = embA(kl-1) - embB(kw-1)（A 朝向）
                ra = key2row.get((pa, kl - 1)); rb = key2row.get((pb, kw - 1))
                a_won, sgn = 0.0, -1.0
            if ra is None or rb is None:
                continue
            hrow[i, j] = ra          # 存 A 侧行；B 侧行需第二个索引
            hsign[i, j] = 1.0
            # 需要两行：用 hrow 存 A 行，B 行经 second array
            hfeat[i, j] = [a_won, sgn * sdiff, sgn * gdiff,
                           float(surf == r["surface"]),
                           np.log1p((r["date"] - dt).days)]
            hrow_b[i, j] = rb
            j += 1
            if j >= MAX_H2H:
                break
        hcnt[i] = j
        if j > 0:
            n_found += 1
        if i % 50000 == 0:
            log.info("  h2h idx row %d/%d found %d", i, nM, n_found)
    log.info("h2h coverage: %.3f", n_found / nM)
    return hrow, hrow_b, hfeat, hcnt


class H2HMemory(nn.Module):
    """历史交手记忆：每次交手 [diff(512) + 5 特征] 投影后按可学习 query 注意力池化。"""

    def __init__(self, d_model: int, d_out: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model + HFEAT_DIM, d_out), nn.GELU(),
            nn.Linear(d_out, d_out))
        self.query = nn.Parameter(torch.randn(d_out) * 0.02)

    def forward(self, diffs, feats, mask):
        # diffs (bs,K,dm), feats (bs,K,F), mask (bs,K) bool (True=有效)
        h = self.proj(torch.cat([diffs, feats], dim=-1))       # (bs,K,d)
        score = (h * self.query).sum(-1) / (h.size(-1) ** 0.5)  # (bs,K)
        score = score.masked_fill(~mask, -1e4)
        att = torch.softmax(score, dim=1)
        att = torch.where(mask.any(1, keepdim=True), att,
                          torch.zeros_like(att))                # 无交手 -> 零向量
        return (att.unsqueeze(-1) * h).sum(1)                   # (bs,d)


class MatchHead(nn.Module):
    def __init__(self, d_model: int, n_extra: int, d_mem: int = 128):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mem = H2HMemory(d_model, d_mem)
        self.out = nn.Linear(d_model + d_mem + n_extra + 1, 1)  # +1 = 有交手史 flag

    def forward(self, D, hdiffs, hfeats, hmask, extra, has_h):
        m = self.mem(hdiffs, hfeats, hmask)
        x = torch.cat([self.norm(D), m, extra, has_h.unsqueeze(1)], dim=1)
        return self.out(x).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="last2", choices=["freeze", "last2", "full"])
    ap.add_argument("--max-epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-base", type=float, default=1e-5)
    ap.add_argument("--swap-aug", type=int, default=1)
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--out", default="fig7_t5_h2h_finetune.json")
    ap.add_argument("--cache", default=str(PROCESSED_DIR / "fig7_t5_h2hft_cache.npz"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s | mode %s | ckpt %s", device, args.mode, args.ckpt)

    matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches_v2.parquet")
    for c in ("A", "B"):
        matches[c] = matches[c].astype(str)
    matches["date"] = pd.to_datetime(matches["date"])
    z = np.load(PROCESSED_DIR / "fig7_t5_cache_v2.npz", allow_pickle=True)
    h2h_df = pd.DataFrame(z["h2h"], columns=H2H_COLS)
    wr_valid = (~h2h_df[["h2h_wr", "h2h_surf_wr", "h2h_recent_wr"]].isna()).to_numpy()
    h2h = h2h_df.fillna(0.0).to_numpy()
    ok_v9 = np.load(PROCESSED_DIR / "fig7_t5_states_pretrain_v9_best.npz")["ok"]
    y = matches["A_won"].to_numpy().astype(np.float32)
    year = matches["date"].dt.year.to_numpy()
    ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(float)
    ctx["is_bo5"] = (matches["best_of"] == 5).astype(float)
    extra_raw = np.hstack([h2h, ctx.to_numpy()]).astype(np.float32)

    if args.smoke:
        keep = np.arange(0, len(matches), 30)
        matches = matches.iloc[keep].reset_index(drop=True)
        h2h = h2h[keep]; wr_valid = wr_valid[keep]; ok_v9 = ok_v9[keep]
        y = y[keep]; year = year[keep]; extra_raw = extra_raw[keep]
        args.max_epochs = 2

    t0 = time.time()
    mw, has = build_match_windows(matches)
    log.info("match-window index built in %.0fs", time.time() - t0)

    # ---- H2H 记忆索引（带磁盘缓存） ----
    try:
        zc = np.load(args.cache if not args.smoke else args.cache + ".smoke")
        hrow_a, hrow_b = zc["hrow_a"], zc["hrow_b"]
        hfeat, hcnt = zc["hfeat"], zc["hcnt"]
        if len(hcnt) != len(matches):
            raise ValueError("cache size mismatch")
        log.info("h2h cache loaded: %s", args.cache)
    except Exception:
        hrow_a, hrow_b, hfeat, hcnt = build_h2h_memory_index(matches)
        if not args.smoke:
            np.savez_compressed(args.cache, hrow_a=hrow_a, hrow_b=hrow_b,
                                hfeat=hfeat, hcnt=hcnt)
            log.info("h2h cache saved: %s", args.cache)

    E = np.load(PROCESSED_DIR / f"fig7_t5_shortlook_{EMB_STEM}_n{EMB_N}.npy")
    E_t = torch.from_numpy(E).to(device)  # ~2.3GB fp32 on GPU
    log.info("h2h embedding bank on %s: %s", device, tuple(E_t.shape))

    mask = ok_v9 & has
    tr = np.where(mask & (year <= 2021))[0]
    va = np.where(mask & (year == 2022))[0]
    te = np.where(mask & (year >= 2023))[0]
    log.info("train/val/test: %d/%d/%d", len(tr), len(va), len(te))

    mu = extra_raw[tr].mean(axis=0); sd = extra_raw[tr].std(axis=0)
    sd[sd < 1e-8] = 1.0
    extra = torch.from_numpy((extra_raw - mu) / sd)
    extra_raw_t = torch.from_numpy(extra_raw)
    mu_t = torch.from_numpy(mu); sd_t = torch.from_numpy(sd)
    wr_valid_t = torch.from_numpy(wr_valid)
    hrow_a_t = torch.from_numpy(hrow_a)
    hrow_b_t = torch.from_numpy(hrow_b)
    hfeat_t = torch.from_numpy(hfeat)
    hcnt_t = torch.from_numpy(hcnt)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(ckpt, device)
    d_model = ckpt["cfg"]["model"]["d_model"]
    head = MatchHead(d_model, extra.shape[1]).to(device)
    set_trainable(model, args.mode)
    base_params = [p for p in model.parameters() if p.requires_grad]
    log.info("trainable base params: %d", sum(p.numel() for p in base_params))
    groups = [{"params": head.parameters(), "lr": args.lr_head, "weight_decay": 1e-2}]
    if base_params:
        groups.append({"params": base_params,
                       "lr": args.lr_base if args.mode != "full" else 3e-6,
                       "weight_decay": 1e-2})
    opt = torch.optim.AdamW(groups)
    lossf = nn.BCEWithLogitsLoss()
    y_t = torch.from_numpy(y)

    def gather_h2h(sel):
        ra = hrow_a_t[sel].to(device)          # (bs,K)
        rb = hrow_b_t[sel].to(device)
        valid = (ra >= 0) & (rb >= 0)
        ea = E_t[ra.clamp(min=0)]
        eb = E_t[rb.clamp(min=0)]
        diffs = (ea - eb) * valid.unsqueeze(-1)
        feats = hfeat_t[sel].to(device)
        return diffs, feats, valid, (hcnt_t[sel] > 0).float().to(device)

    @torch.no_grad()
    def predict(idx, bs=512):
        model.eval(); head.eval()
        outs = []
        for s in range(0, len(idx), bs):
            sel = idx[s:s + bs]
            slots = torch.cat([mw["slotA"][sel], mw["slotB"][sel]])
            mkw = {}
            if hasattr(model, "decay_theta"):
                mkw["pad_mask"] = mw["pad"][slots].to(device)
            out = model(mw["numeric"][slots].to(device),
                        mw["surface"][slots].to(device),
                        mw["tier"][slots].to(device), **mkw)
            S = out["state"]
            diffs, feats, valid, has_h = gather_h2h(sel)
            logits = head(S[:len(sel)] - S[len(sel):], diffs, feats, valid,
                          extra[sel].to(device), has_h)
            outs.append(logits)
        return torch.cat(outs)

    rng = np.random.default_rng(0)
    best_auc, best_state, bad = -np.inf, None, 0
    for ep in range(args.max_epochs):
        model.train(); head.train()
        order = rng.permutation(tr)
        ep_loss, nb = 0.0, 0
        for s0 in range(0, len(order), args.bs):
            sel = order[s0:s0 + args.bs]
            sA = mw["slotA"][sel]; sB = mw["slotB"][sel]
            lbl = y_t[sel]
            ex = extra_raw_t[sel].clone()
            hsel = slice(None)
            fa = hrow_a_t[sel].clone(); fb = hrow_b_t[sel].clone()
            ft = hfeat_t[sel].clone(); cn = hcnt_t[sel].clone()
            if args.swap_aug:
                flip = torch.from_numpy(rng.random(len(sel)) < 0.5)
                sA, sB = torch.where(flip, sB, sA), torch.where(flip, sA, sB)
                lbl = torch.where(flip, 1.0 - lbl, lbl)
                for j, c in enumerate((1, 2, 3)):
                    v = wr_valid_t[sel][:, j] & flip
                    ex[v, c] = 1.0 - ex[v, c]
                # 交换 A/B：交手差换行、符号翻转；结果特征翻转
                fa2 = torch.where(flip.unsqueeze(1), fb, fa)
                fb2 = torch.where(flip.unsqueeze(1), fa, fb)
                fa, fb = fa2, fb2
                flp = flip.unsqueeze(1)
                ft[..., 0] = torch.where(flp, 1.0 - ft[..., 0], ft[..., 0])
                ft[..., 1] = torch.where(flp, -ft[..., 1], ft[..., 1])
                ft[..., 2] = torch.where(flp, -ft[..., 2], ft[..., 2])
            slots = torch.cat([sA, sB])
            mkw = {}
            if hasattr(model, "decay_theta"):
                mkw["pad_mask"] = mw["pad"][slots].to(device)
            out = model(mw["numeric"][slots].to(device),
                        mw["surface"][slots].to(device),
                        mw["tier"][slots].to(device), **mkw)
            S = out["state"]
            valid = (fa >= 0) & (fb >= 0)
            ea = E_t[fa.clamp(min=0).to(device)]
            eb = E_t[fb.clamp(min=0).to(device)]
            diffs = (ea - eb) * valid.unsqueeze(-1).to(device)
            logits = head(S[:len(sel)] - S[len(sel):], diffs,
                          ft.to(device), valid.to(device),
                          ((ex - mu_t) / sd_t).to(device),
                          (cn > 0).float().to(device))
            loss = lossf(logits, lbl.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(head.parameters()) + base_params, 1.0)
            opt.step()
            ep_loss += float(loss); nb += 1
        p_va = torch.sigmoid(predict(va)).cpu().numpy()
        va_auc = float(roc_auc_score(y[va], p_va))
        va_ll = log_loss(y[va], np.clip(p_va, 1e-7, 1 - 1e-7))
        log.info("ep%d | loss %.4f | val AUC %.4f logloss %.4f | %.0fs",
                 ep, ep_loss / max(nb, 1), va_auc, va_ll, time.time() - t0)
        if va_auc > best_auc:
            best_auc, bad = va_auc, 0
            best_state = (copy.deepcopy(model.state_dict()),
                          copy.deepcopy(head.state_dict()))
        else:
            bad += 1
            if bad >= args.patience:
                log.info("early stop at ep%d", ep)
                break

    model.load_state_dict(best_state[0])
    head.load_state_dict(best_state[1])
    p_te = torch.sigmoid(predict(te)).cpu().numpy()
    res = {
        "n": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "mode": args.mode, "window": WINDOW_SIZE, "h2h_emb_n": EMB_N,
        "max_h2h": MAX_H2H,
        "h2h_coverage_test": float((hcnt_t[te] > 0).float().mean()),
        "val_auc": best_auc,
        "test": {
            "auc": float(roc_auc_score(y[te], p_te)),
            "acc": float(accuracy_score(y[te], p_te > 0.5)),
            "logloss": float(log_loss(y[te], np.clip(p_te, 1e-7, 1 - 1e-7))),
        },
    }
    out_path = TABLES_DIR / args.out
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log.info("TEST AUC %.4f acc %.4f | saved %s",
             res["test"]["auc"], res["test"]["acc"], out_path)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
