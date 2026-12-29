"""T1 对比模型：同结构 Transformer 但不预训练（scratch），直接监督训练。

与 fig6_t1_finetune.py 的差别只有两点：
- 模型参数随机初始化（不加载 pretrain_v2_best 权重）；
- 从头训练需要更大 lr（3e-4），其余数据、增强、CV 协议完全一致。

输出：results/tables/fig6_t1_scratch.json + fig6_t1_ft_{target}_scratch_full_aug1.npy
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
from .fig6_t1_finetune import (PlayerWindowDataset, TemporalHead, collate_players,
                               forward_states, predict_probs)

log = logging.getLogger("fig6_t1_scratch")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v2_best.pt"


def reset_model(model: torch.nn.Module) -> None:
    for m in model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    with torch.no_grad():
        model.mask_token.normal_(0.0, 0.02)
        model.cls_token.normal_(0.0, 0.02)


def train_one_fold(model, head, data, tr_players, ytr, device, seed,
                   max_epochs: int = 60, patience: int = 12):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(tr_players))
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=seed, stratify=ytr)
    tr_p = [tr_players[i] for i in tr_idx]
    va_p = [tr_players[i] for i in va_idx]
    y_tr, y_va = ytr[tr_idx], ytr[va_idx]

    groups = [{"params": head.parameters(), "lr": 1e-3, "weight_decay": 1e-2},
              {"params": model.parameters(), "lr": 3e-4, "weight_decay": 1e-2}]
    opt = torch.optim.AdamW(groups)
    neg, pos = float((y_tr == 0).sum()), float((y_tr == 1).sum())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(neg / max(pos, 1.0), 3.0),
                                                         device=device))
    best_auc, best_state, bad = -np.inf, None, 0
    for ep in range(max_epochs):
        model.train(); head.train()
        order = rng.permutation(len(tr_p))
        for s in range(0, len(order), 16):
            sel = order[s:s + 16]
            batch = collate_players([(data.items(tr_p[i]), float(y_tr[i])) for i in sel],
                                    augment=True, rng=rng)
            H, wmask = forward_states(model, batch, device, augment=True)
            loss = lossf(head(H, wmask), batch["y"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(head.parameters()) + list(model.parameters()), 1.0)
            opt.step()
        p_va = predict_probs(model, head, data, va_p, y_va, device)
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
    ap.add_argument("--targets", nargs="+", default=["top20", "top10"])
    ap.add_argument("--out", default="fig6_t1_scratch.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(2027)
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

    results = {"n_players": len(players), "init": "random", "repeats": args.repeats,
               "targets": {}}
    for target in args.targets:
        y = lab[target].to_numpy()
        oof = np.zeros(len(players)); cnt = np.zeros(len(players), dtype=int)
        for r in range(args.repeats):
            skf = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(0, 2**31 - 1)))
            for fold, (tr, te) in enumerate(skf.split(np.zeros(len(players)), y)):
                model = build_model(ckpt, device)
                reset_model(model)
                head = TemporalHead(d_model=ckpt["cfg"]["model"]["d_model"]).to(device)
                tr_p = [players[i] for i in tr]
                t0 = time.time()
                model, head, inner_auc = train_one_fold(
                    model, head, data, tr_p, y[tr], device,
                    seed=int(rng.integers(0, 2**31 - 1)))
                p = predict_probs(model, head, data, [players[i] for i in te], y[te], device)
                oof[te] += p; cnt[te] += 1
                log.info("%s | scratch r%d f%d | inner %.4f | %.0fs",
                         target, r, fold, inner_auc, time.time() - t0)
        p = oof / cnt
        auc = float(roc_auc_score(y, p))
        results["targets"][target] = {"scratch_full_aug1": {"auc": auc}}
        np.save(TABLES_DIR / f"fig6_t1_ft_{target}_scratch_full_aug1.npy", p)
        log.info("== %s scratch pooled OOF AUC %.4f ==", target, auc)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / args.out).write_text(json.dumps(results, indent=1))
    print(json.dumps(results["targets"], indent=1))


if __name__ == "__main__":
    main()
