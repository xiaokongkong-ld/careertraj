"""2017+ 晚出道队列前瞻评估（Table 9 配套）：AUC + PR-AUC + 球员级 bootstrap CI。

读出器与 fig6_t1_topn 相同（ExtraTrees 500 树, min_samples_leaf=5），
在 2005-2016 主队列（n=1138）上全量训练，在 2017 年后出道球员上评估
attainment-to-date（Top-10 / Top-20）。

用法：
  python -m careertraj.experiments.fig10_late_debut \
      --emb-tag pretrain_v18_dual_hoxp_s42_best_2005_v2 --tag v18hoxp
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from ..paths import PROCESSED_DIR, RESULTS_DIR
from .fig6_t1 import build_features, build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset

log = logging.getLogger("fig10_late_debut")

THRESHOLDS = (10, 20)


def boot_ci(y, p, rng, n_boot=500):
    """球员级 bootstrap：AUC / PR-AUC 的 95% CI。"""
    aucs, prs = [], []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
        prs.append(average_precision_score(y[idx], p[idx]))
    f = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return f(aucs), f(prs)


def boot_diff(y, pa, pb, rng, n_boot=500):
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
    diffs = np.asarray(diffs)
    return float((diffs > 0).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-tag", default="pretrain_v18_dual_hoxp_s42_best_2005_v2")
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--tag", default="v18hoxp")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    data = PlayerWindowDataset(60, window_end=None, max_windows=7,
                               windows_name=args.windows_name)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)

    X = np.load(PROCESSED_DIR / f"embeddings_{args.emb_tag}.npy", mmap_mode="r")
    import pandas as pd
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{args.emb_tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    meta = meta.reset_index(drop=True)
    emb = build_features(meta, np.asarray(X), pool="mean")
    emb.index = emb.index.astype(str)
    hand = build_handcrafted(args.windows_name)
    hand.index = hand.index.astype(str)

    train_cohort = [p for p in lab[(lab["n_matches"] >= 60) &
                    (first >= "2005-01-01") & (first <= "2016-12-31")].index
                    if p in emb.index and p in hand.index and p in data.player_windows]
    late_cohort = [p for p in lab[(lab["n_matches"] >= 60) &
                   (first >= "2017-01-01")].index
                   if p in emb.index and p in hand.index and p in data.player_windows]
    log.info("train cohort: %d | late cohort: %d", len(train_cohort), len(late_cohort))

    rng = np.random.default_rng(42)
    out = {"emb_tag": args.emb_tag, "n_train": len(train_cohort),
           "n_eval": len(late_cohort), "thresholds": {}}
    for K in THRESHOLDS:
        ytr = (lab.loc[train_cohort, "best_rank"].to_numpy() <= K).astype(int)
        yte = (lab.loc[late_cohort, "best_rank"].to_numpy() <= K).astype(int)
        row = {"n_eval": len(late_cohort), "n_pos_eval": int(yte.sum()),
               "base_rate": round(float(yte.mean()), 4), "models": {}}
        for mname, Xm in (("embed", emb), ("hand", hand)):
            Xtr = Xm.loc[train_cohort].to_numpy()
            Xte = Xm.loc[late_cohort].to_numpy()
            med = np.nanmedian(Xtr, axis=0)
            med = np.where(np.isnan(med), 0.0, med)
            Xtr = np.where(np.isnan(Xtr), med, Xtr)
            Xte = np.where(np.isnan(Xte), med, Xte)
            m = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=5,
                                     n_jobs=-1,
                                     random_state=int(rng.integers(0, 2**31 - 1)))
            m.fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1]
            auc = float(roc_auc_score(yte, p))
            pr = float(average_precision_score(yte, p))
            auc_ci, pr_ci = boot_ci(yte, p, rng)
            row["models"][mname] = {
                "auc": round(auc, 4), "pr_auc": round(pr, 4),
                "auc_ci95": [round(v, 4) for v in auc_ci],
                "pr_auc_ci95": [round(v, 4) for v in pr_ci],
            }
            np.save(RESULTS_DIR / "tables" /
                    f"fig10_late_debut_{args.tag}_pred_{mname}_top{K}.npy", p)
            log.info("top%d %-5s AUC %.4f [%.4f, %.4f] PR %.4f [%.4f, %.4f]",
                     K, mname, auc, *auc_ci, pr, *pr_ci)
        pa = row["models"]["embed"]; pb = row["models"]["hand"]
        row["p_auc_diff_gt0"] = round(boot_diff(
            yte,
            np.load(RESULTS_DIR / "tables" / f"fig10_late_debut_{args.tag}_pred_embed_top{K}.npy"),
            np.load(RESULTS_DIR / "tables" / f"fig10_late_debut_{args.tag}_pred_hand_top{K}.npy"),
            rng), 4)
        out["thresholds"][f"top{K}"] = row

    with open(RESULTS_DIR / "tables" / f"fig10_late_debut_{args.tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    log.info("saved %s", RESULTS_DIR / "tables" / f"fig10_late_debut_{args.tag}.json")


if __name__ == "__main__":
    main()
