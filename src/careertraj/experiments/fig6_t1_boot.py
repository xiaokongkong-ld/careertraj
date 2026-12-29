"""T1 球员级配对 bootstrap：v15 − 手工/Elo 的 AUC 差 95% CI 与 P(Δ>0)。

读取 fig6_t1_topn 已保存的 OOF 预测（embed/hand/elo），对球员重抽样 500 次，
同一次抽样内计算各模型 AUC，报告成对差。协议与网格任务的 bootstrap 一致。

用法：python -m careertraj.experiments.fig6_t1_boot --tag v15snap10
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
from sklearn.metrics import roc_auc_score

from ..paths import RESULTS_DIR, TABLES_DIR
from .fig6_t1 import build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset

log = logging.getLogger("fig6_t1_boot")
THRESHOLDS = [5, 10, 20, 50]
N_BOOT = 500


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--emb-tag", default=None,
                    help="嵌入标签；提供后按嵌入索引再过滤队列，与 topn 的 common 对齐")
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    # 与 fig6_t1_topn 完全相同的队列与标签顺序
    data = PlayerWindowDataset(60, window_end=None, max_windows=7,
                               windows_name=args.windows_name)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    if args.emb_tag:
        import pandas as pd
        from ..paths import PROCESSED_DIR
        from .fig6_t1_topn import pd_read
        meta = pd_read(args.emb_tag)
        X = np.load(PROCESSED_DIR / f"embeddings_{args.emb_tag}.npy",
                    mmap_mode="r")
        from .fig6_t1 import build_features
        emb_idx = build_features(meta, np.asarray(X), pool="mean").index.astype(str)
        hand_idx = build_handcrafted(args.windows_name).index.astype(str)
        keep = set(emb_idx) & set(hand_idx)
        players = [p for p in players if p in keep]

    # OOF 顺序 = topn 脚本里 common 的顺序：players 中同时出现在 emb/hand 索引者。
    # topn 的 oof npy 不存球员名，但其 common = players 中在 emb.index 且 hand.index 者，
    # 与这里 players 过滤后再过滤的方式一致；为稳妥重新构建标签向量：
    # topn 里 cohort 过滤后未再按 emb/hand 丢弃（两个索引都覆盖全部 cohort），
    # 因此 players 即 common，顺序一致。
    lab = lab.loc[players]
    n = len(players)
    rng = np.random.default_rng(0)
    out = {"tag": args.tag, "n_players": n, "n_boot": N_BOOT, "thresholds": {}}

    for T in THRESHOLDS:
        y = (lab["best_rank"].to_numpy() <= T).astype(int)
        p_emb = np.load(TABLES_DIR /
                        f"fig6_t1_topn_{args.tag}_oof_embed_v9_top{T}.npy")
        p_hand = np.load(TABLES_DIR /
                         f"fig6_t1_topn_{args.tag}_oof_hand_top{T}.npy")
        p_elo = np.load(TABLES_DIR /
                        f"fig6_t1_topn_{args.tag}_oof_elo_top{T}.npy")
        assert len(p_emb) == n, f"top{T}: oof {len(p_emb)} != players {n}"

        # 球员级配对 bootstrap（T1 每行就是一个球员，直接对行抽样）
        d_hand, d_elo = [], []
        aucs = {"embed": [], "hand": [], "elo": []}
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            if y[idx].sum() in (0, len(idx)):
                continue
            a_e = roc_auc_score(y[idx], p_emb[idx])
            a_h = roc_auc_score(y[idx], p_hand[idx])
            a_l = roc_auc_score(y[idx], p_elo[idx])
            aucs["embed"].append(a_e); aucs["hand"].append(a_h)
            aucs["elo"].append(a_l)
            d_hand.append(a_e - a_h); d_elo.append(a_e - a_l)

        res = {"base": {"embed": float(roc_auc_score(y, p_emb)),
                        "hand": float(roc_auc_score(y, p_hand)),
                        "elo": float(roc_auc_score(y, p_elo))}}
        for name, arr in aucs.items():
            arr = np.array(arr)
            res.setdefault("ci", {})[name] = [
                float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
        for key, arr in (("embed-hand", d_hand), ("embed-elo", d_elo)):
            arr = np.array(arr)
            res.setdefault("delta", {})[key] = {
                "mean": float(arr.mean()),
                "lo": float(np.percentile(arr, 2.5)),
                "hi": float(np.percentile(arr, 97.5)),
                "p_pos": float((arr > 0).mean())}
        out["thresholds"][f"top{T}"] = res
        log.info("top%-3d embed %.4f hand %.4f | Δhand %+.4f [%.4f, %.4f] P=%.2f",
                 T, res["base"]["embed"], res["base"]["hand"],
                 res["delta"]["embed-hand"]["mean"],
                 res["delta"]["embed-hand"]["lo"],
                 res["delta"]["embed-hand"]["hi"],
                 res["delta"]["embed-hand"]["p_pos"])

    path = TABLES_DIR / f"fig6_t1_boot_{args.tag}.json"
    path.write_text(json.dumps(out, indent=1))
    log.info("saved %s", path)


if __name__ == "__main__":
    main()
