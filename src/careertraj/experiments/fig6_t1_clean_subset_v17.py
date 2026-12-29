"""T1 干净子集评测：仅预训练 test 池球员（生涯从未参与预训练/模型选择）。

回应审稿疑点：T1 的 3×5 CV 与预训练哈希划分未对齐，可能存在生涯信息泄漏。
本脚本在与主表相同的 1,154 人队列中，只保留预训练 test 池球员（哈希划分
中既未训练也未参与 checkpoint 选择的 ~1/10），在其上重跑 T1 四档
（我们 v16 + 手工 ET + Elo，同一 ET/读出协议），并报球员级 bootstrap CI。
输出 results/tables/fig6_t1_clean_subset_v17.json
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from careertraj.paths import PROCESSED_DIR, TABLES_DIR  # noqa: E402
from careertraj.experiments.fig6_t1 import (  # noqa: E402
    build_features, build_handcrafted, build_labels)
from careertraj.experiments.fig6_t1_finetune import (  # noqa: E402
    PlayerWindowDataset)
from careertraj.experiments.fig6_t1_topn import pd_read  # noqa: E402

log = logging.getLogger("fig6_t1_clean_subset")
EMB_TAG = "pretrain_v17_first_t2021_best_2005_v2"
THRESHOLDS = (5, 10, 20, 50)
N_BOOT = 1000


def oof_pred(X, y, kind, repeats=3):
    oof = np.zeros(len(y)); cnt = np.zeros(len(y), dtype=int)
    rng = np.random.default_rng(42)
    for r in range(repeats):
        skf = StratifiedKFold(5, shuffle=True,
                              random_state=int(rng.integers(0, 2**31 - 1)))
        for tr, te in skf.split(X, y):
            if len(np.unique(y[tr])) < 2:
                # 单类训练折：输出训练集先验概率
                oof[te] += float(y[tr].mean()); cnt[te] += 1
                continue
            if kind == "lr":
                m = make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=2000))
            else:
                m = ExtraTreesClassifier(
                    n_estimators=500, min_samples_leaf=5, n_jobs=-1,
                    random_state=int(rng.integers(0, 2**31 - 1)))
            m.fit(X[tr], y[tr])
            proba = m.predict_proba(X[te])
            cls1 = list(m.classes_).index(1) if 1 in m.classes_ else None
            oof[te] += proba[:, cls1] if cls1 is not None else 0.0
            cnt[te] += 1
    return oof / cnt


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sp = json.loads((PROCESSED_DIR / "splits_v2.json").read_text())
    pre_test = set(sp["players"]["test"])     # 完全未参与预训练
    pre_val = set(sp["players"]["val"])       # 仅参与 checkpoint 选择

    data = PlayerWindowDataset(60, window_end=None, max_windows=7,
                               windows_name="state_windows_2005_v2.parquet")
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]

    X = np.load(PROCESSED_DIR / f"embeddings_{EMB_TAG}.npy", mmap_mode="r")
    meta = pd_read(EMB_TAG)
    emb = build_features(meta, np.asarray(X), pool="mean")
    emb.index = emb.index.astype(str)
    hand = build_handcrafted("state_windows_2005_v2.parquet")
    hand.index = hand.index.astype(str)
    elo_cols = [c for c in lab.columns if c.startswith("elo_")]

    common = [p for p in players if p in emb.index and p in hand.index]
    subsets = {
        "pretrain_test": [p for p in common if p in pre_test],
        "pretrain_val+test": [p for p in common if p in pre_test or p in pre_val],
    }
    out = {"emb_tag": EMB_TAG, "protocol": "3x5 OOF, ET readout (elo: LR)"}
    rng = np.random.default_rng(0)
    for sname, plist in subsets.items():
        lab_s = lab.loc[plist]
        Xs = {
            "ours": np.nan_to_num(emb.loc[plist].to_numpy(dtype="float64"), nan=0.0),
            "hand": np.nan_to_num(hand.loc[plist].to_numpy(dtype="float64"), nan=0.0),
            "elo": np.nan_to_num(lab_s[elo_cols].to_numpy(dtype="float64"), nan=0.0),
        }
        res = {"n": len(plist), "tiers": {}}
        log.info("== subset %s n=%d ==", sname, len(plist))
        for T in THRESHOLDS:
            y = (lab_s["best_rank"].to_numpy() <= T).astype(int)
            pos = int(y.sum())
            tier = {"n_pos": pos}
            preds = {}
            for mname, Xm in Xs.items():
                kind = "lr" if mname == "elo" else "et"
                preds[mname] = oof_pred(Xm, y, kind)
                tier[mname] = {"auc": float(roc_auc_score(y, preds[mname]))}
                log.info("%s top%-3d %-5s AUC %.4f (pos %d)",
                         sname, T, mname, tier[mname]["auc"], pos)
            # 球员级配对 bootstrap：ours - hand
            if pos >= 5:
                pl_arr = np.array(plist)
                upl = np.unique(pl_arr)
                d = []
                for _ in range(N_BOOT):
                    samp = rng.choice(upl, size=len(upl), replace=True)
                    m = np.isin(pl_arr, samp)
                    if len(np.unique(y[m])) < 2:
                        continue
                    d.append(roc_auc_score(y[m], preds["ours"][m])
                             - roc_auc_score(y[m], preds["hand"][m]))
                d = np.array(d)
                tier["delta_ours_hand"] = {
                    "mean": float(d.mean()),
                    "lo": float(np.percentile(d, 2.5)),
                    "hi": float(np.percentile(d, 97.5)),
                    "p_pos": float((d > 0).mean())}
                log.info("  Δ ours-hand: %+.4f [%.4f, %.4f] P=%.2f",
                         d.mean(), np.percentile(d, 2.5),
                         np.percentile(d, 97.5), (d > 0).mean())
            res["tiers"][f"top{T}"] = tier
        out[sname] = res

    (TABLES_DIR / "fig6_t1_clean_subset_v17.json").write_text(
        json.dumps(out, indent=1))
    log.info("saved fig6_t1_clean_subset_v17.json")


if __name__ == "__main__":
    main()
