"""T1 + TabM 式集成头：一个 head 模拟 k 棵"树"，专打手工 ExtraTrees。

思路（TabM, ICLR 2025 的轻量化落地）：共享 GRU 骨干 + k 个独立子预测头，
训练时每个子头走独立 dropout（弱预测多样化），评估时 k 个 logit 取平均
（集成方差缩减）。骨干微调协议与 fig6_t1_finetune 完全一致。

用法：python -m careertraj.experiments.fig6_t1_tabm --repeats 3 --heads 8
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..paths import RESULTS_DIR, TABLES_DIR
from ..embed import build_model
from .fig6_t1 import build_labels
from .fig6_t1_finetune import (PlayerWindowDataset, collate_players, predict_probs,
                               train_one_fold)

log = logging.getLogger("fig6_t1_tabm")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v2_best.pt"


class TabMHead(nn.Module):
    """共享 GRU 骨干 + k 个独立子预测头（独立 dropout），评估取 logit 均值。"""

    def __init__(self, d_model: int = 512, hidden: int = 128, dropout: float = 0.4,
                 n_heads: int = 8):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden),
                                 nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.n_heads = n_heads
        self.drops = nn.ModuleList([nn.Dropout(dropout) for _ in range(n_heads)])
        self.heads = nn.ModuleList([nn.Linear(2 * hidden, 1) for _ in range(n_heads)])

    def forward(self, H: torch.Tensor, wmask: torch.Tensor) -> torch.Tensor:
        z = self.inp(H) * wmask.unsqueeze(-1)
        o, _ = self.gru(z)
        logits = self.att(o).squeeze(-1).masked_fill(~wmask, -1e9)
        a = torch.softmax(logits, dim=1).unsqueeze(-1)
        pooled = (o * a).sum(dim=1)
        outs = [h(d(pooled)) for h, d in zip(self.heads, self.drops)]
        return torch.stack(outs, dim=0).mean(dim=0).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--plan", default="best", choices=["best", "last2", "full"])
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--out", default="fig6_t1_tabm.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(2029)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s | heads: %d", device, args.heads)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    data = PlayerWindowDataset(ckpt["cfg"]["data"]["window_size"])
    lab = build_labels(); lab.index = lab.index.astype(str)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]
    log.info("players with windows: %d", len(players))

    results = {"n_players": len(players), "heads": args.heads, "repeats": args.repeats,
               "targets": {}}
    for target in ("top20", "top10"):
        mode = {"top20": "last2", "top10": "full"}[target] if args.plan == "best" else args.plan
        y = lab[target].to_numpy()
        oof = np.zeros(len(players)); cnt = np.zeros(len(players), dtype=int)
        for r in range(args.repeats):
            skf = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(0, 2**31 - 1)))
            for fold, (tr, te) in enumerate(skf.split(np.zeros(len(players)), y)):
                model = build_model(ckpt, device)
                head = TabMHead(d_model=ckpt["cfg"]["model"]["d_model"],
                                n_heads=args.heads).to(device)
                tr_p = [players[i] for i in tr]
                model, head, inner_auc = train_one_fold(
                    model, head, data, tr_p, y[tr], device, mode, True,
                    seed=int(rng.integers(0, 2**31 - 1)))
                p = predict_probs(model, head, data, [players[i] for i in te], y[te], device)
                oof[te] += p; cnt[te] += 1
                log.info("%s | tabm%d-%s r%d f%d | inner %.4f",
                         target, args.heads, mode, r, fold, inner_auc)
        p = oof / cnt
        auc = float(roc_auc_score(y, p))
        key = f"tabm{args.heads}_{mode}_aug1"
        results["targets"][target] = {key: {"auc": auc}}
        np.save(TABLES_DIR / f"fig6_t1_ft_{target}_{key}.npy", p)
        log.info("== %s %s pooled OOF AUC %.4f ==", target, key, auc)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / args.out).write_text(json.dumps(results, indent=1))
    print(json.dumps(results["targets"], indent=1))


if __name__ == "__main__":
    main()
