# v6 滑动单窗口探针：与 fig13 完全同协议（LR, C=1.0, 3×5, seeds 100-102），
# 只重跑嵌入侧（手工 ET 侧不变），同时输出 soft + hard AUC
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from careertraj.experiments.fig6_t1 import build_labels
from careertraj.paths import PROCESSED_DIR


def soft_auc(y, p, tau=0.1, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.where(y == 1)[0]; N = np.where(y == 0)[0]
    if len(P) == 0 or len(N) == 0:
        return float("nan")
    i = rng.choice(P, n); j = rng.choice(N, n)
    return float(np.mean(1 / (1 + np.exp(-(p[i] - p[j]) / tau))))


def cv_probs(F, y, reps=3):
    oof = np.zeros(len(y)); cnt = np.zeros(len(y))
    F = np.nan_to_num(np.asarray(F, dtype=np.float64), nan=0.0)
    for r in range(reps):
        skf = StratifiedKFold(5, shuffle=True, random_state=100 + r)
        for tr, te in skf.split(F, y):
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, C=1.0))
            clf.fit(F[tr], y[tr])
            oof[te] += clf.predict_proba(F[te])[:, 1]; cnt[te] += 1
    return oof / cnt


lab = build_labels(); lab.index = lab.index.astype(str)
first = pd.to_datetime(lab["first_match_date"])
coh = lab[(lab["n_matches"] >= 60) & (first >= "2005-01-01") & (first <= "2016-12-31")]

meta = pd.read_parquet(PROCESSED_DIR / "embeddings_pretrain_v6_best_meta.parquet")
meta["player_id"] = meta["player_id"].astype(str)
X = np.load(PROCESSED_DIR / "embeddings_pretrain_v6_best.npy", mmap_mode="r")

emb_idx = {}
for pid, g in meta.groupby("player_id"):
    emb_idx[pid] = dict(zip(g["end_career_match_no"], g.index))


def nearest(d, x, tol=2):
    best, bd = None, tol + 1
    for e in d:
        if abs(e - x) < bd:
            best, bd = e, abs(e - x)
    return best


y20_all = coh["top20"]
all_pids = [p for p in coh.index if p in emb_idx]
oof_store = {}
print(" pos |   n  | v6_soft v6_hard")
for x in range(20, 201, 5):
    pids, ei = [], []
    for p in all_pids:
        e1 = nearest(emb_idx[p], x)
        if e1 is not None:
            pids.append(p); ei.append(emb_idx[p][e1])
    if len(pids) < 60:
        continue
    y = y20_all.loc[pids].to_numpy()
    E = np.asarray(X[ei])
    p_ours = cv_probs(E, y)
    oof_store[f"y_{x}"], oof_store[f"ours_{x}"] = y, p_ours
    print(f" {x:3d} | {len(pids):4d} | {soft_auc(y, p_ours):.4f}  {roc_auc_score(y, p_ours):.4f}",
          flush=True)

np.savez_compressed(PROCESSED_DIR / "fig13_sliding_oof_v6.npz", **oof_store)
print("saved -> fig13_sliding_oof_v6.npz")
