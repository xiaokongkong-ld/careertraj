"""Table 10 案例球员重跑：主模型 (v18hoxp) 状态 + ExtraTrees 读出器，
在 2005-2016 主队列上全量训练，输出 11 名晚出道案例球员的
P(Slam) / P(Top-10) / P(Top-20)（embed 与 hand 两个管线）。

用法：
  python -m careertraj.experiments.fig10_case_players --tag v18hoxp
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from ..paths import PROCESSED_DIR, RESULTS_DIR, PLAYER_MATCHES_PARQUET
from .fig6_t1 import build_features, build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset

log = logging.getLogger("fig10_case_players")

CASE_NAMES = [
    "Mirra Andreeva", "Emma Navarro", "Victoria Mboko", "Maya Joint",
    "Linda Noskova", "Jack Draper", "Ben Shelton", "Jakub Mensik",
    "Arthur Fils", "Learner Tien", "Joao Fonseca",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-tag", default="pretrain_v18_dual_hoxp_s42_best_2005_v2")
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--tag", default="v18hoxp")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    data = PlayerWindowDataset(60, window_end=50, max_windows=7,
                               windows_name=args.windows_name)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)

    X = np.load(PROCESSED_DIR / f"embeddings_{args.emb_tag}.npy", mmap_mode="r")
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{args.emb_tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    meta = meta.reset_index(drop=True)
    emb = build_features(meta, np.asarray(X), pool="mean", window_end=50)
    emb.index = emb.index.astype(str)
    hand = build_handcrafted(args.windows_name, window_end=50)
    hand.index = hand.index.astype(str)

    train_cohort = [p for p in lab[(lab["n_matches"] >= 60) &
                    (first >= "2005-01-01") & (first <= "2016-12-31")].index
                    if p in emb.index and p in hand.index and p in data.player_windows]
    log.info("train cohort: %d", len(train_cohort))

    # 名字 -> player_id
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET,
                         columns=["player_id", "player_name", "tier", "round", "won"])
    pm["player_id"] = pm["player_id"].astype(str)
    slam_winners = set(pm[(pm["tier"] == "G") & (pm["round"] == "F") & (pm["won"] == 1)]
                       ["player_id"].unique())
    name2id = (pm.drop_duplicates("player_name")
                 .set_index("player_name")["player_id"].to_dict())

    rng = np.random.default_rng(42)
    rows = []
    for name in CASE_NAMES:
        pid = name2id.get(name)
        if pid is None or pid not in emb.index:
            log.warning("missing: %s -> %s", name, pid)
            continue
        rec = {"name": name, "player_id": pid,
               "best_rank": int(lab.loc[pid, "best_rank"]),
               "debut_year": int(str(lab.loc[pid, "first_match_date"])[:4]),
               "realized_slam": int(pid in slam_winners)}
        targets = {
            "slam": np.array([int(p in slam_winners) for p in train_cohort]),
            "top10": (lab.loc[train_cohort, "best_rank"].to_numpy() <= 10).astype(int),
            "top20": (lab.loc[train_cohort, "best_rank"].to_numpy() <= 20).astype(int),
        }
        for target, ytr in targets.items():
            for mname, Xm in (("embed", emb), ("hand", hand)):
                Xtr = Xm.loc[train_cohort].to_numpy()
                med = np.nanmedian(Xtr, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
                Xtr = np.where(np.isnan(Xtr), med, Xtr)
                xte = Xm.loc[[pid]].to_numpy()
                xte = np.where(np.isnan(xte), med, xte)
                m = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=5,
                                         n_jobs=-1,
                                         random_state=int(rng.integers(0, 2**31 - 1)))
                m.fit(Xtr, ytr)
                rec[f"p_{target}_{mname}"] = round(float(m.predict_proba(xte)[0, 1]), 3)
        rows.append(rec)
        log.info("%-18s rank=%4d slam=%d  p_slam %.3f/%.3f  p10 %.3f/%.3f  p20 %.3f/%.3f",
                 name, rec["best_rank"], rec["realized_slam"],
                 rec["p_slam_embed"], rec["p_slam_hand"],
                 rec["p_top10_embed"], rec["p_top10_hand"],
                 rec["p_top20_embed"], rec["p_top20_hand"])

    with open(RESULTS_DIR / "tables" / f"fig10_case_players_{args.tag}.json", "w") as f:
        json.dump(rows, f, indent=1)
    log.info("saved %s", RESULTS_DIR / "tables" / f"fig10_case_players_{args.tag}.json")


if __name__ == "__main__":
    main()
