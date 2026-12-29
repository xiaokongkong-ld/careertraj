"""T5 微调 v11 版：端到端微调 v11 基座做单场胜负预测（零评分输入）。

与 fig7_t5_finetune.py 的差异：
- 检查点默认 pretrain_v11_best.pt；窗口 = 交手前恰好最近 50 场
  （复用 fig7_t5_shortlook 的 n50 窗口表，与短回望探针同口径）；
- extra 特征 = h2h×5 + 场地/级别 ctx，**不含任何 Elo 列**；
- 掩码 = ok_v9 & 双方均有 50 场短窗（与短回望探针完全一致，test n=68,481）；
- 早停与主指标均为 hard AUC（val=2022）。
- 交换增强只翻转 h2h 三个胜率列（对称列不动）。

用法：
  python -m careertraj.experiments.fig7_t5_finetune_v11 --mode last2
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
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from ..dataset import WindowTokenDataset
from ..embed import build_model
from ..paths import PROCESSED_DIR, RESULTS_DIR, TABLES_DIR
from .fig6_t1_finetune import set_trainable
from .fig7_t5 import H2H_COLS

log = logging.getLogger("fig7_t5_finetune_v11")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v16_dyn_t2021_best.pt"
WINDOWS_N50 = PROCESSED_DIR / "fig7_t5_shortlook_windows_pretrain_v11_best_n50.parquet"
WINDOW_SIZE = 50


def build_match_windows(matches, window_size=WINDOW_SIZE):
    """每场比赛 -> A/B 赛前最近 window_size 场窗口的 token 张量。

    返回 slotA/slotB（唯一窗口槽位，-1 = 无窗口）、token 张量、has 掩码。
    """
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
    A = matches["A"].to_numpy()
    B = matches["B"].to_numpy()
    kA = matches["kA"].to_numpy()
    kB = matches["kB"].to_numpy()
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
    log.info("both-sides window coverage: %.3f", has.mean())

    uniq = np.unique(np.concatenate([idxA[has], idxB[has]]))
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
        if s % 20000 == 0:
            log.info("  extract %d/%d", s, len(uniq))
    slotA = torch.from_numpy(np.array([slot_of.get(int(w), -1) for w in idxA]))
    slotB = torch.from_numpy(np.array([slot_of.get(int(w), -1) for w in idxB]))
    return {"slotA": slotA, "slotB": slotB, "numeric": numeric,
            "surface": surface, "tier": tier, "pad": pad}, has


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
        slots = torch.cat([mw["slotA"][sel], mw["slotB"][sel]])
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
    ap.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    ap.add_argument("--out", default="fig7_t5_finetune_v16.json")
    ap.add_argument("--dump-preds", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s | mode %s | ckpt %s", device, args.mode, args.ckpt)

    # ---- 数据（与短回望探针完全同口径） ----
    matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches_v2.parquet")
    z = np.load(PROCESSED_DIR / "fig7_t5_cache_v2.npz", allow_pickle=True)
    h2h_df = pd.DataFrame(z["h2h"], columns=H2H_COLS)
    wr_valid = (~h2h_df[["h2h_wr", "h2h_surf_wr", "h2h_recent_wr"]].isna()).to_numpy()
    h2h = h2h_df.fillna(0.0).to_numpy()
    ok_v9 = np.load(PROCESSED_DIR / "fig7_t5_states_pretrain_v9_best.npz")["ok"]
    y = matches["A_won"].to_numpy().astype(np.float32)
    year = matches["date"].dt.year.to_numpy()
    ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(float)
    ctx["is_bo5"] = (matches["best_of"] == 5).astype(float)
    # 列布局: 0..4 h2h | 5.. ctx（无 Elo）
    extra_raw = np.hstack([h2h, ctx.to_numpy()]).astype(np.float32)
    log.info("extra dim=%d (h2h %d + ctx %d)", extra_raw.shape[1],
             len(H2H_COLS), ctx.shape[1])

    if args.smoke:
        # 全时段均匀抽稀（约 1/30），保证 train/val/test 都有样本
        keep = np.arange(0, len(matches), 30)
        matches = matches.iloc[keep].reset_index(drop=True)
        h2h = h2h[keep]; wr_valid = wr_valid[keep]; ok_v9 = ok_v9[keep]
        y = y[keep]; year = year[keep]; extra_raw = extra_raw[keep]
        args.max_epochs = 2

    t0 = time.time()
    mw, has = build_match_windows(matches, window_size=args.window_size)
    log.info("match-window index built in %.0fs", time.time() - t0)
    mask = ok_v9 & has
    tr = np.where(mask & (year <= 2021))[0]
    va = np.where(mask & (year == 2022))[0]
    te = np.where(mask & (year >= 2023))[0]
    log.info("train/val/test: %d/%d/%d", len(tr), len(va), len(te))

    mu = extra_raw[tr].mean(axis=0)
    sd = extra_raw[tr].std(axis=0)
    sd[sd < 1e-8] = 1.0
    extra = torch.from_numpy((extra_raw - mu) / sd)
    extra_raw_t = torch.from_numpy(extra_raw)
    mu_t = torch.from_numpy(mu)
    sd_t = torch.from_numpy(sd)
    wr_valid_t = torch.from_numpy(wr_valid)

    # ---- 微调 ----
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(ckpt, device)
    d_model = ckpt["cfg"]["model"]["d_model"]
    head = MatchHead(d_model, extra.shape[1]).to(device)

    set_trainable(model, args.mode)
    base_params = [p for p in model.parameters() if p.requires_grad]
    log.info("trainable base params: %d", sum(p.numel() for p in base_params))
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
    best_auc, best_state, bad = -np.inf, None, 0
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
                for j, c in enumerate((1, 2, 3)):  # h2h 三个 wr 列
                    v = wr_valid_t[sel][:, j] & flip
                    ex[v, c] = 1.0 - ex[v, c]
            slots = torch.cat([sA, sB])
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
    p_te = torch.sigmoid(predict(model, head, mw, extra, te, device)).cpu().numpy()
    res = {
        "n": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "mode": args.mode, "window": args.window_size,
        "val_auc": best_auc,
        "test": {
            "auc": float(roc_auc_score(y[te], p_te)),
            "acc": float(accuracy_score(y[te], p_te > 0.5)),
            "logloss": float(log_loss(y[te], np.clip(p_te, 1e-7, 1 - 1e-7))),
        },
    }
    out_path = TABLES_DIR / args.out
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    if args.dump_preds:
        p_va_best = torch.sigmoid(predict(model, head, mw, extra, va, device)).cpu().numpy()
        np.savez(PROCESSED_DIR / args.dump_preds,
                 y=y[te], p=p_te,
                 A=matches["A"].to_numpy()[te], B=matches["B"].to_numpy()[te],
                 elo_diff=matches["elo_diff"].to_numpy()[te],
                 y_va=y[va], p_va=p_va_best)
    log.info("TEST AUC %.4f acc %.4f | saved %s",
             res["test"]["auc"], res["test"]["acc"], out_path)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
