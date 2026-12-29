"""T1 多任务微调：主任务 Top-N + 辅助生涯结局监督，专门压手工 ExtraTrees。

辅助任务（同为生涯结局标签，仅作训练监督，不作输入）：
  - top50 / top100 二分类（best_rank 派生）
  - log1p(best_rank) 回归（缩放到 ~[0,1]）
共享 GRU backbone，多任务 loss 反传进基座（last2/full 微调）。
协议与 fig6_t1_finetune 完全一致：3×5 重复分层选手级 CV，pooled OOF AUC。

用法：python -m careertraj.experiments.fig6_t1_multitask --repeats 3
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from ..paths import RESULTS_DIR, TABLES_DIR
from ..embed import build_model
from .fig6_t1 import build_labels
from .fig6_t1_finetune import (PlayerWindowDataset, collate_players, forward_states,
                               set_trainable)

log = logging.getLogger("fig6_t1_multitask")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v2_best.pt"


class MTHead(nn.Module):
    """共享 GRU backbone + 4 个输出头：main / top50 / top100 / log-best-rank。"""

    def __init__(self, d_model: int = 512, hidden: int = 128, dropout: float = 0.4):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.GELU(),
                                 nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        feat = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, hidden), nn.GELU())
        self.feat = feat
        self.main = nn.Linear(hidden, 1)
        self.top50 = nn.Linear(hidden, 1)
        self.top100 = nn.Linear(hidden, 1)
        self.rank = nn.Linear(hidden, 1)

    def forward(self, H: torch.Tensor, wmask: torch.Tensor) -> dict:
        z = self.inp(H) * wmask.unsqueeze(-1)
        o, _ = self.gru(z)
        logits = self.att(o).squeeze(-1).masked_fill(~wmask, -1e9)
        a = torch.softmax(logits, dim=1).unsqueeze(-1)
        pooled = (o * a).sum(dim=1)
        f = self.feat(pooled)
        return {"main": self.main(f).squeeze(-1), "top50": self.top50(f).squeeze(-1),
                "top100": self.top100(f).squeeze(-1), "rank": self.rank(f).squeeze(-1)}


@torch.no_grad()
def predict_main(model, head, data, players, device, batch_size: int = 16) -> np.ndarray:
    model.eval(); head.eval()
    preds = np.zeros(len(players), dtype=float)
    for s in range(0, len(players), batch_size):
        chunk = players[s:s + batch_size]
        batch = collate_players([(data.items(p), 0.0) for p in chunk],
                                augment=False, rng=np.random.default_rng(0))
        H, wmask = forward_states(model, batch, device, augment=False)
        preds[s:s + len(chunk)] = torch.sigmoid(head(H, wmask)["main"]).cpu().numpy()
    return preds


def train_one_fold(model, head, data, tr_players, Y, device, mode, seed,
                   max_epochs: int = 60, patience: int = 12):
    """Y: dict main/top50/top100/rank 的目标数组（与 tr_players 对齐）。"""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(tr_players))
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=seed,
                                      stratify=Y["main"])
    tr_p = [tr_players[i] for i in tr_idx]
    va_p = [tr_players[i] for i in va_idx]

    set_trainable(model, mode)
    base_params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": head.parameters(), "lr": 1e-3, "weight_decay": 1e-2}]
    if base_params:
        groups.append({"params": base_params, "lr": 1e-5 if mode != "full" else 3e-6,
                       "weight_decay": 1e-2})
    opt = torch.optim.AdamW(groups)
    y_main = Y["main"][tr_idx]
    neg, pos = float((y_main == 0).sum()), float((y_main == 1).sum())
    pw = torch.tensor(min(neg / max(pos, 1.0), 3.0), device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    bce_aux = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss()

    def batch_targets(sel):
        return {k: torch.tensor(v[tr_idx][sel], dtype=torch.float32, device=device)
                for k, v in Y.items()}

    best_auc, best_state, bad = -np.inf, None, 0
    for ep in range(max_epochs):
        model.train(); head.train()
        order = rng.permutation(len(tr_p))
        for s in range(0, len(order), 16):
            sel = order[s:s + 16]
            batch = collate_players([(data.items(tr_p[i]), 0.0) for i in sel],
                                    augment=True, rng=rng)
            H, wmask = forward_states(model, batch, device, augment=True)
            out = head(H, wmask)
            t = batch_targets(sel)
            loss = (bce(out["main"], t["main"])
                    + 0.3 * bce_aux(out["top50"], t["top50"])
                    + 0.3 * bce_aux(out["top100"], t["top100"])
                    + 0.2 * huber(out["rank"], t["rank"]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(head.parameters()) + base_params, 1.0)
            opt.step()
        p_va = predict_main(model, head, data, va_p, device)
        y_va = Y["main"][va_idx]
        auc = roc_auc_score(y_va, p_va) if len(np.unique(y_va)) > 1 else 0.5
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = (copy.deepcopy(model.state_dict()), copy.deepcopy(head.state_dict()))
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state[0]); head.load_state_dict(best_state[1])
    return model, head, best_auc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--plan", default="best", choices=["best", "last2", "full"],
                    help="best=top20用last2、top10用full；或强制单一模式")
    ap.add_argument("--out", default="fig6_t1_multitask.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(2028)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s", device)

    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    data = PlayerWindowDataset(ckpt["cfg"]["data"]["window_size"])
    lab = build_labels(); lab.index = lab.index.astype(str)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]
    log.info("players with windows: %d", len(players))

    rank_scaled = np.log1p(lab["best_rank"].to_numpy(dtype=float)) / np.log1p(1000.0)
    results = {"n_players": len(players), "repeats": args.repeats, "targets": {}}
    for target in ("top20", "top10"):
        mode = {"top20": "last2", "top10": "full"}[target] if args.plan == "best" else args.plan
        Y = {"main": lab[target].to_numpy().astype(float),
             "top50": (lab["best_rank"] <= 50).to_numpy().astype(float),
             "top100": (lab["best_rank"] <= 100).to_numpy().astype(float),
             "rank": rank_scaled}
        y = lab[target].to_numpy()
        oof = np.zeros(len(players)); cnt = np.zeros(len(players), dtype=int)
        for r in range(args.repeats):
            skf = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(0, 2**31 - 1)))
            for fold, (tr, te) in enumerate(skf.split(np.zeros(len(players)), y)):
                model = build_model(ckpt, device)
                head = MTHead(d_model=ckpt["cfg"]["model"]["d_model"]).to(device)
                tr_p = [players[i] for i in tr]
                Ytr = {k: v[tr] for k, v in Y.items()}
                t0 = time.time()
                model, head, inner_auc = train_one_fold(
                    model, head, data, tr_p, Ytr, device, mode,
                    seed=int(rng.integers(0, 2**31 - 1)))
                p = predict_main(model, head, data, [players[i] for i in te], device)
                oof[te] += p; cnt[te] += 1
                log.info("%s | mt-%s r%d f%d | inner %.4f | %.0fs",
                         target, mode, r, fold, inner_auc, time.time() - t0)
        p = oof / cnt
        auc = float(roc_auc_score(y, p))
        key = f"mt_{mode}_aug1"
        results["targets"][target] = {key: {"auc": auc}}
        np.save(TABLES_DIR / f"fig6_t1_ft_{target}_{key}.npy", p)
        log.info("== %s %s pooled OOF AUC %.4f ==", target, key, auc)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / args.out).write_text(json.dumps(results, indent=1))
    print(json.dumps(results["targets"], indent=1))


if __name__ == "__main__":
    main()
