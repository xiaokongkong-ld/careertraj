"""T1 从头训练对照（同 n≈1,148 队列版）：v11 架构随机初始化，直接监督训练。

与 fig6_t1_scratch.py 的差别：
- 使用 pretrain_v11_best.pt 的架构配置（arch v6, d=512, window_size 60）；
- 使用 state_windows_2005_v2.parquet，与主实验（fig6_t1_topn）同一队列；
- 默认四个目标 top5/top10/top20/top50。

输出：results/tables/fig6_t1_scratch_v2.json + fig6_t1_ft_{target}_scratchv2_full_aug1.npy
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..paths import RESULTS_DIR, TABLES_DIR
from ..embed import build_model
from .fig6_t1 import build_labels
from .fig6_t1_finetune import PlayerWindowDataset, TemporalHead, predict_probs
from .fig6_t1_scratch import reset_model, train_one_fold

log = logging.getLogger("fig6_t1_scratch_v2")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v11_best.pt"
WINDOWS_NAME = "state_windows_2005_v2.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--targets", nargs="+", type=int,
                    default=[5, 10, 20, 50], help="best_rank 阈值")
    ap.add_argument("--out", default="fig6_t1_scratch_v2.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(2027)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s", device)

    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    data = PlayerWindowDataset(ckpt["cfg"]["data"]["window_size"],
                               windows_name=WINDOWS_NAME)
    lab = build_labels(); lab.index = lab.index.astype(str)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]
    log.info("players with windows: %d", len(players))

    results = {"n_players": len(players), "init": "random", "arch": "v11",
               "repeats": args.repeats, "targets": {}}
    for T in args.targets:
        target = f"top{T}"
        y = (lab["best_rank"].to_numpy() <= T).astype(int)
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
                log.info("%s | scratch-v2 r%d f%d | inner %.4f | %.0fs",
                         target, r, fold, inner_auc, time.time() - t0)
        p = oof / cnt
        auc = float(roc_auc_score(y, p))
        results["targets"][target] = {"scratch_full_aug1": {"auc": auc},
                                      "n_pos": int(y.sum())}
        np.save(TABLES_DIR / f"fig6_t1_ft_{target}_scratchv2_full_aug1.npy", p)
        log.info("== %s scratch-v2 pooled OOF AUC %.4f (pos %d) ==", target, auc, y.sum())

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / args.out).write_text(json.dumps(results, indent=1))
    print(json.dumps(results["targets"], indent=1))


if __name__ == "__main__":
    import json
    main()
