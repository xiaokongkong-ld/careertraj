# 合并图数据：滑动单窗口探针（实线）+ 累计输入（虚线），x=生涯场次 20..200
# 实线：每个窗口端点 x，只用 end==x 的那一个窗口（嵌入 LR 探针 / 手工 ET 探针），soft AUC
# 虚线：手工 ET 累计（end<=x 的特征均值，全位置）+ CareerTraj 微调四点（W50/100/150/200，从 OOF npy 算 soft）
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from careertraj.experiments.fig6_t1 import build_labels, feature_columns
from careertraj.paths import PROCESSED_DIR, STATE_WINDOWS_PARQUET, TABLES_DIR


def soft_auc(y, p, tau=0.1, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.where(y == 1)[0]; N = np.where(y == 0)[0]
    if len(P) == 0 or len(N) == 0:
        return float("nan")
    i = rng.choice(P, n); j = rng.choice(N, n)
    return float(np.mean(1 / (1 + np.exp(-(p[i] - p[j]) / tau))))


lab = build_labels(); lab.index = lab.index.astype(str)
first = pd.to_datetime(lab["first_match_date"])
coh = lab[(lab["n_matches"] >= 60) & (first >= "2005-01-01") & (first <= "2016-12-31")]

meta = pd.read_parquet(PROCESSED_DIR / "embeddings_pretrain_v2_best_2005_meta.parquet")
meta["player_id"] = meta["player_id"].astype(str)
X = np.load(PROCESSED_DIR / "embeddings_pretrain_v2_best_2005.npy", mmap_mode="r")

win = pd.read_parquet(STATE_WINDOWS_PARQUET.with_name("state_windows_2005.parquet"))
win["player_id"] = win["player_id"].astype(str)
feats = feature_columns(win)

meta_by_end = {e: g for e, g in meta.groupby("end_career_match_no")}
win_by_key = win.set_index(["player_id", "end_career_match_no"])

# 每个球员：end -> 嵌入行号 / end -> 手工行号
emb_idx = {}
for pid, g in meta.groupby("player_id"):
    emb_idx[pid] = dict(zip(g["end_career_match_no"], g.index))
hand_idx = {}
for pid, g in win.groupby("player_id"):
    hand_idx[pid] = dict(zip(g["end_career_match_no"], g.index))

POSITIONS = list(range(20, 201, 5))


def nearest(d, x, tol=2):
    best, bd = None, tol + 1
    for e in d:
        if abs(e - x) < bd:
            best, bd = e, abs(e - x)
    return best


def cv_probs(F, y, kind, reps=3):
    oof = np.zeros(len(y)); cnt = np.zeros(len(y))
    F = np.nan_to_num(np.asarray(F, dtype=np.float64), nan=0.0)
    for r in range(reps):
        skf = StratifiedKFold(5, shuffle=True, random_state=100 + r)
        for tr, te in skf.split(F, y):
            if kind == "lr":
                clf = make_pipeline(StandardScaler(),
                                    LogisticRegression(max_iter=2000, C=1.0))
            else:
                clf = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5,
                                           n_jobs=-1, random_state=42 + r)
            clf.fit(F[tr], y[tr])
            oof[te] += clf.predict_proba(F[te])[:, 1]; cnt[te] += 1
    return oof / cnt


y20_all = coh["top20"]
all_pids = [p for p in coh.index if p in emb_idx]
rows = []
oof_store = {}
for x in POSITIONS:
    # 滑动窗口：每名球员取端点距 x 最近（±2 场）的那个窗口
    pids, ei, hi = [], [], []
    for p in all_pids:
        e1 = nearest(emb_idx[p], x); e2 = nearest(hand_idx.get(p, {}), x)
        if e1 is not None and e2 is not None:
            pids.append(p); ei.append(emb_idx[p][e1]); hi.append(hand_idx[p][e2])
    if len(pids) < 60:
        continue
    y = y20_all.loc[pids].to_numpy()
    E = np.asarray(X[ei])
    H = win.loc[hi, feats].to_numpy(dtype=np.float64)
    # 累计手工：同一批球员，各自 end<=x 的窗口均值（缺窗球员用其最早窗口仍满足 <=x+2）
    pid_set = set(pids)
    hc_all = (win[(win["end_career_match_no"] <= x + 2) & (win["player_id"].isin(pid_set))]
              .groupby("player_id")[feats].mean())
    keep = [p for p in pids if p in hc_all.index]
    idx_k = [pids.index(p) for p in keep]
    y_k = y20_all.loc[keep].to_numpy()
    hc = hc_all.loc[keep].to_numpy(dtype=np.float64)
    p_ours = cv_probs(E, y, "lr")
    p_et = cv_probs(H, y, "et")
    oof_store[f"y_{x}"], oof_store[f"ours_{x}"], oof_store[f"et_{x}"] = y, p_ours, p_et
    row = {"end": int(x), "n": len(pids),
           "ours_slide": soft_auc(y, p_ours),
           "et_slide": soft_auc(y, p_et),
           "et_cum": soft_auc(y_k, cv_probs(hc, y_k, "et"))}
    rows.append(row)
    print(f"x={x:3d} n={row['n']:3d} | ours_slide {row['ours_slide']:.4f} | "
          f"et_slide {row['et_slide']:.4f} | et_cum {row['et_cum']:.4f}", flush=True)

# CareerTraj 微调累计四点（OOF npy -> soft AUC）
fin = {}
meta_pids = set(meta["player_id"].unique())
players_ft = [p for p in coh.index if p in meta_pids]
y_ft = lab.loc[players_ft, "top20"].to_numpy()
for w, tag in [(50, "fig6_t1_ft_top20_last2_aug1.npy"),
               (100, "fig6_t1_ft_top20_last2_aug1_v2_w100.npy"),
               (150, "fig6_t1_ft_top20_last2_aug1_v2_w150.npy"),
               (200, "fig6_t1_ft_top20_last2_aug1_v2_w200.npy")]:
    p = np.load(TABLES_DIR / tag)
    fin[w] = soft_auc(y_ft, p)
    print(f"finetune cumulative W={w}: {fin[w]:.4f}", flush=True)

json.dump({"sliding": rows, "finetune_cum": fin},
          open(PROCESSED_DIR / "fig13_merged_window.json", "w"), indent=1)
np.savez_compressed(PROCESSED_DIR / "fig13_sliding_oof.npz", **oof_store)
print("saved fig13_merged_window.json + fig13_sliding_oof.npz")
