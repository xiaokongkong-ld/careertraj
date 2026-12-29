"""T1 动力学特征实验：生涯里程碑预测加入动量特征。

特征（每球员）：
  base  = mean-pool 的前若干窗状态（与 fig6_t1_topn 同口径，512d）
  diff  = s_50 - s_20（前 50 场增量，512d）
  vel   = v_φ(s_50)（动力学预测器在第 50 场的瞬时速度场，512d）
组合：base / base+diff / base+diff+vel，同 CV 协议（ET 500，5 折 × 3 重复）。

用法：
  python -m careertraj.experiments.fig6_t1_dynfeat \
      --emb-tag pretrain_v14_dyn2_t2021_best_2005_v2 \
      --ckpt pretrain_v14_dyn2_t2021_best --tag dyn2
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, RESULTS_DIR
from ..pretrain_v14 import DynamicalDriftPredictor
from .fig6_t1 import build_features, build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset

log = logging.getLogger("fig6_t1_dynfeat")
THRESHOLDS = [5, 10, 20, 50]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-tag", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tag", default="dynfeat")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    data = PlayerWindowDataset(60, window_end=None, max_windows=7,
                               windows_name=args.windows_name)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]

    X = np.asarray(np.load(PROCESSED_DIR / f"embeddings_{args.emb_tag}.npy",
                           mmap_mode="r"))
    meta = pd_read(args.emb_tag)
    base = build_features(meta, X, pool="mean")
    base.index = base.index.astype(str)

    # s_50 / s_20 精确端点索引
    key2row = {(p, int(k)): i for i, (p, k) in
               enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
    # 动力学场：v,a = predictor.net(s)
    ckpt = torch.load(RESULTS_DIR / "checkpoints" / f"{args.ckpt}.pt",
                      map_location="cpu", weights_only=False)
    pred = DynamicalDriftPredictor(512)
    pred.load_state_dict(ckpt["predictor"])
    pred.eval()

    diff, vel = {}, {}
    with torch.no_grad():
        for p in players:
            r50 = key2row.get((p, 50))
            r20 = key2row.get((p, 20))
            if r50 is None or r20 is None:
                continue
            s50 = torch.from_numpy(np.asarray(X[r50])).unsqueeze(0)
            v, a = pred.net(s50).chunk(2, dim=-1)
            diff[p] = np.asarray(X[r50]) - np.asarray(X[r20])
            vel[p] = v.squeeze(0).numpy()
    log.info("players=%d, with s50&s20: %d", len(players), len(diff))

    common = [p for p in players if p in base.index and p in diff]
    lab = lab.loc[common]
    B = np.nan_to_num(base.loc[common].to_numpy(dtype="float64"), nan=0.0)
    D = np.nan_to_num(np.stack([diff[p] for p in common]).astype("float64"),
                      nan=0.0)
    V = np.nan_to_num(np.stack([vel[p] for p in common]).astype("float64"),
                      nan=0.0)

    hand = build_handcrafted(args.windows_name)
    hand.index = hand.index.astype(str)
    H = np.nan_to_num(hand.loc[common].to_numpy(dtype="float64"), nan=0.0)

    Xs = {
        "base": B,
        "base+diff": np.hstack([B, D]),
        "base+diff+vel": np.hstack([B, D, V]),
        "hand": H,
    }
    results = {"n_players": len(common), "emb_tag": args.emb_tag,
               "thresholds": {}}
    for T in THRESHOLDS:
        y = (lab["best_rank"].to_numpy() <= T).astype(int)
        res_t = {"n_pos": int(y.sum()), "models": {}}
        for mname, Xm in Xs.items():
            oof = np.zeros(len(common)); cnt = np.zeros(len(common), dtype=int)
            rng = np.random.default_rng(42)
            for r in range(args.repeats):
                skf = StratifiedKFold(5, shuffle=True,
                                      random_state=int(rng.integers(0, 2**31 - 1)))
                for tr, te in skf.split(Xm, y):
                    m = ExtraTreesClassifier(
                        n_estimators=500, min_samples_leaf=5, n_jobs=-1,
                        random_state=int(rng.integers(0, 2**31 - 1)))
                    m.fit(Xm[tr], y[tr])
                    oof[te] += m.predict_proba(Xm[te])[:, 1]; cnt[te] += 1
            p = oof / cnt
            auc = float(roc_auc_score(y, p))
            res_t["models"][mname] = {"auc": auc}
            log.info("== top%-4d %-14s AUC %.4f ==", T, mname, auc)
        results["thresholds"][f"top{T}"] = res_t

    out = RESULTS_DIR / "tables" / f"fig6_t1_dynfeat_{args.tag}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved %s", out)
    for T in THRESHOLDS:
        r = results["thresholds"][f"top{T}"]
        print(f"top{T:>3}: " + " | ".join(
            f"{m} {v['auc']:.4f}" for m, v in r["models"].items()))


def pd_read(tag: str):
    import pandas as pd
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    return meta.reset_index(drop=True)


if __name__ == "__main__":
    main()
