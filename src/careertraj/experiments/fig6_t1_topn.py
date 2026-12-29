"""T1 多位次分类：前 50 场 -> Top-{5,10,20,50,100} 达成（hard AUC）。

同队列同协议：2005-2016 出道、>=60 场、>=3 窗口，3x5 选手级分层 CV，pooled OOF。
特征组（直接对比，无拼接）：
  embed_v9 : v9 冻结嵌入前 7 窗 mean pooling + ExtraTrees
  hand     : 手工 82 维 signature 均值 + ExtraTrees
  elo      : Elo 轨迹特征 + LogisticRegression

用法：python -m careertraj.experiments.fig6_t1_topn --emb-tag pretrain_v9_best_2005_v2
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, RESULTS_DIR
from .fig6_t1 import build_features, build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset

log = logging.getLogger("fig6_t1_topn")

THRESHOLDS = (5, 10, 20, 50, 100)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-tag", default="pretrain_v9_best_2005_v2")
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--window-end", type=int, default=50,
                    help="strict career-early cutoff: only windows ending at "
                         "or before this career match enter features")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    data = PlayerWindowDataset(60, window_end=args.window_end, max_windows=7,
                               windows_name=args.windows_name)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]

    X = np.load(PROCESSED_DIR / f"embeddings_{args.emb_tag}.npy", mmap_mode="r")
    meta = pd_read(args.emb_tag)
    emb = build_features(meta, np.asarray(X), pool="mean",
                         window_end=args.window_end)
    emb.index = emb.index.astype(str)

    hand = build_handcrafted(args.windows_name, window_end=args.window_end)
    hand.index = hand.index.astype(str)
    elo_cols = [c for c in lab.columns if c.startswith("elo_")]
    elo = lab[elo_cols]

    common = [p for p in players if p in emb.index and p in hand.index]
    log.info("cohort: %d", len(common))
    Xs = {
        "embed_v9": np.nan_to_num(emb.loc[common].to_numpy(dtype="float64"), nan=0.0),
        "hand": np.nan_to_num(hand.loc[common].to_numpy(dtype="float64"), nan=0.0),
        "elo": np.nan_to_num(elo.loc[common].to_numpy(dtype="float64"), nan=0.0),
    }

    results = {"n_players": len(common), "emb_tag": args.emb_tag,
               "thresholds": {}}
    for T in THRESHOLDS:
        y = (lab.loc[common, "best_rank"].to_numpy() <= T).astype(int)
        pos = int(y.sum())
        res_t = {"n_pos": pos, "prevalence": pos / len(common), "models": {}}
        for mname, Xm in Xs.items():
            oof = np.zeros(len(common)); cnt = np.zeros(len(common), dtype=int)
            rng = np.random.default_rng(42)
            for r in range(args.repeats):
                skf = StratifiedKFold(5, shuffle=True,
                                      random_state=int(rng.integers(0, 2**31 - 1)))
                for tr, te in skf.split(Xm, y):
                    if mname == "elo":
                        m = make_pipeline(StandardScaler(),
                                          LogisticRegression(max_iter=2000))
                    else:
                        m = ExtraTreesClassifier(
                            n_estimators=500, min_samples_leaf=5, n_jobs=-1,
                            random_state=int(rng.integers(0, 2**31 - 1)))
                    m.fit(Xm[tr], y[tr])
                    oof[te] += m.predict_proba(Xm[te])[:, 1]; cnt[te] += 1
            p = oof / cnt
            auc = float(roc_auc_score(y, p))
            res_t["models"][mname] = {"auc": auc}
            log.info("== top%-4d %-9s AUC %.4f (pos %d) ==", T, mname, auc, pos)
            np.save(RESULTS_DIR / "tables" /
                    f"fig6_t1_topn_{args.tag}_oof_{mname}_top{T}.npy", p)
        results["thresholds"][f"top{T}"] = res_t

    out = RESULTS_DIR / "tables" / f"fig6_t1_topn_{args.tag}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved %s", out)
    for T in THRESHOLDS:
        r = results["thresholds"][f"top{T}"]
        line = f"top{T:>3} (pos {r['n_pos']:>4}): "
        line += " | ".join(f"{m} {v['auc']:.4f}" for m, v in r["models"].items())
        print(line)


def pd_read(tag: str):
    import pandas as pd
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    return meta.reset_index(drop=True)


if __name__ == "__main__":
    main()
