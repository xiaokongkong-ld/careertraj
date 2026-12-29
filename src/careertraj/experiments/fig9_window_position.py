# 窗口位置分析：生涯中第 k 个窗口（≈50 场粒度）单独 vs 累计，对 Top-20/10 的预测力
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from careertraj.experiments.fig6_t1 import build_labels
from careertraj.paths import PROCESSED_DIR

def soft_auc(y, p, tau=0.1, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.where(y == 1)[0]; N = np.where(y == 0)[0]
    i = rng.choice(P, n); j = rng.choice(N, n)
    return float(np.mean(1 / (1 + np.exp(-(p[i] - p[j]) / tau))))

X = np.load(PROCESSED_DIR / "embeddings_pretrain_v2_best_2005.npy", mmap_mode="r")
meta = pd.read_parquet(PROCESSED_DIR / "embeddings_pretrain_v2_best_2005_meta.parquet")
meta["player_id"] = meta["player_id"].astype(str)
lab = build_labels(); lab.index = lab.index.astype(str)
first = pd.to_datetime(lab["first_match_date"])
coh = lab[(lab["n_matches"] >= 60) & (first >= "2005-01-01") & (first <= "2016-12-31")]

players, win_idx = [], []
for pid in coh.index:
    g = meta[meta["player_id"] == pid].sort_values("end_career_match_no")
    if len(g) >= 7:
        players.append(pid)
        win_idx.append(g.index.to_numpy()[:7])
W = np.stack([np.asarray(X[idx]) for idx in win_idx])  # [N, 7, D]
ends = [int(meta.loc[i, "end_career_match_no"].iloc[0] if hasattr(meta.loc[i], 'iloc') else 0) for i in []]
# 用端点场次做 x 轴标签（取全体球员该窗口位的中位数）
end_mat = np.array([[int(meta.loc[i, "end_career_match_no"]) for i in idx] for idx in win_idx])
x_labels = np.median(end_mat, axis=0).astype(int)

def cv_auc(F, y, reps=3):
    oof = np.zeros(len(y)); cnt = np.zeros(len(y))
    for r in range(reps):
        skf = StratifiedKFold(5, shuffle=True, random_state=100 + r)
        for tr, te in skf.split(F, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
            clf.fit(F[tr], y[tr])
            oof[te] += clf.predict_proba(F[te])[:, 1]; cnt[te] += 1
    p = oof / cnt
    return soft_auc(y, p), roc_auc_score(y, p)

print("players:", len(players), "| window end medians:", x_labels.tolist())
out = {}
for target in ["top20", "top10"]:
    y = lab.loc[players, target].to_numpy()
    rows = []
    for k in range(7):
        s_soft, s_hard = cv_auc(W[:, k], y)                      # 单窗口
        c_soft, c_hard = cv_auc(W[:, :k + 1].mean(axis=1), y)    # 累计均值
        rows.append({"k": k + 1, "end": int(x_labels[k]),
                     "single_soft": s_soft, "single_hard": s_hard,
                     "cum_soft": c_soft, "cum_hard": c_hard})
        print(f"{target} win{k+1} (~{x_labels[k]} matches): single soft {s_soft:.4f} | cum soft {c_soft:.4f}")
    out[target] = rows

import json
json.dump(out, open(PROCESSED_DIR / "fig9_window_position.json", "w"), indent=1)
