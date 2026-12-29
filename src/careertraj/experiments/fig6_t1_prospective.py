"""T1 前瞻分析：剔除第 50 场前已达标的球员后重算 AUC / PR-AUC。

回答审稿意见：入组要求 >=60 场但第 50 场做预测，有多少球员在预测时点
已经达标？剔除这些"已达标"球员后，模型对"未来首次达标"的预测能力如何？

复用 fig6_t1_topn 的队列构建与 pooled OOF 预测（不重训模型），
仅按 player_matches 中的排名轨迹重新划分评估子集。

用法：
  python -m careertraj.experiments.fig6_t1_prospective \
      --emb-tag pretrain_v18_dual_hoxp_s42_best_2005_v2 --tag v18hoxp
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..paths import PROCESSED_DIR, RESULTS_DIR, PLAYER_MATCHES_PARQUET
from .fig6_t1 import build_features, build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset

log = logging.getLogger("fig6_t1_prospective")

THRESHOLDS = (5, 10, 20, 50)


def first_attain_match_no() -> pd.Series:
    """每个球员首次 rank<=K 时的 career_match_no（对任意 K 取首次达标场次）。"""
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET,
                         columns=["player_id", "career_match_no", "rank"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm = pm.sort_values(["player_id", "career_match_no"])
    out = {}
    # 向量化：对每个阈值分别算首次达标场次太慢，直接存 (match_no, rank) 的累计最优
    g = pm.groupby("player_id")
    rec = pd.DataFrame({
        "best_rank": g["rank"].min(),
    })
    # 首次达到生涯最佳区间的场次不够，需要逐阈值；用 rank 的 cummax 反向思路：
    # 对每个球员，rank<=K 的首行即首次达标。
    for K in THRESHOLDS:
        hit = pm[pm["rank"] <= K]
        first_hit = hit.groupby("player_id")["career_match_no"].min()
        out[K] = first_hit
    return rec, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-tag", default="pretrain_v18_dual_hoxp_s42_best_2005_v2")
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--tag", default="v18hoxp")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    # ---- 复现 fig6_t1_topn 的队列与 OOF 顺序 ----
    data = PlayerWindowDataset(60, window_end=None, max_windows=7,
                               windows_name=args.windows_name)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]

    X = np.load(PROCESSED_DIR / f"embeddings_{args.emb_tag}.npy", mmap_mode="r")
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{args.emb_tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    meta = meta.reset_index(drop=True)
    emb = build_features(meta, np.asarray(X), pool="mean")
    emb.index = emb.index.astype(str)
    hand = build_handcrafted(args.windows_name)
    hand.index = hand.index.astype(str)

    common = [p for p in players if p in emb.index and p in hand.index]
    log.info("cohort: %d", len(common))
    assert len(common) == 1138, f"cohort size mismatch: {len(common)}"

    _, first_hit = first_attain_match_no()

    results = {"n_players": len(common), "emb_tag": args.emb_tag,
               "thresholds": {}}
    for K in THRESHOLDS:
        y_all = (lab.loc[common, "best_rank"].to_numpy() <= K).astype(int)
        fh = first_hit[K].reindex(common)
        # 预测时点（第 50 场）前已达标：首次达标场次 <= 50
        already = (fh <= 50).fillna(False).to_numpy()
        n_already = int((already & (y_all == 1)).sum())
        keep = ~already
        y_p = y_all[keep]
        n_pos_p = int(y_p.sum())
        row = {"n_pos_total": int(y_all.sum()),
               "n_already_by_50": n_already,
               "n_prospective": int(keep.sum()),
               "n_pos_prospective": n_pos_p,
               "models": {}}
        for mname in ("embed_v9", "hand", "elo"):
            p = np.load(RESULTS_DIR / "tables" /
                        f"fig6_t1_topn_{args.tag}_oof_{mname}_top{K}.npy")
            # 全队列 sanity check
            auc_full = roc_auc_score(y_all, p)
            if n_pos_p > 0 and n_pos_p < keep.sum():
                auc_p = roc_auc_score(y_p, p[keep])
                pr_p = average_precision_score(y_p, p[keep])
                pr_full = average_precision_score(y_all, p)
            else:
                auc_p = pr_p = pr_full = float("nan")
            row["models"][mname] = {
                "auc_full": round(float(auc_full), 4),
                "pr_auc_full": round(float(pr_full), 4),
                "auc_prospective": round(float(auc_p), 4),
                "pr_auc_prospective": round(float(pr_p), 4),
            }
            log.info("top%d %s | full %.4f | prosp n=%d pos=%d auc %.4f pr %.4f",
                     K, mname, auc_full, keep.sum(), n_pos_p, auc_p, pr_p)
        results["thresholds"][f"top{K}"] = row

    out = RESULTS_DIR / "tables" / f"fig6_t1_prospective_{args.tag}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
