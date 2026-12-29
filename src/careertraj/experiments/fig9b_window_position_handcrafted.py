# 窗口位置分析·手工特征对照：同一批球员、同样的 7 个生涯窗口，
# 用 state window 手工特征（ExtraTrees 探针）做 单窗口 vs 累计，与嵌入探针同口径对比。
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from careertraj.experiments.fig6_t1 import build_labels, feature_columns
from careertraj.paths import PROCESSED_DIR, STATE_WINDOWS_PARQUET


def soft_auc(y, p, tau=0.1, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.where(y == 1)[0]; N = np.where(y == 0)[0]
    i = rng.choice(P, n); j = rng.choice(N, n)
    return float(np.mean(1 / (1 + np.exp(-(p[i] - p[j]) / tau))))


# ---- 与 fig9 完全相同的球员集合与窗口对齐 ----
meta = pd.read_parquet(PROCESSED_DIR / "embeddings_pretrain_v2_best_2005_meta.parquet")
meta["player_id"] = meta["player_id"].astype(str)
lab = build_labels(); lab.index = lab.index.astype(str)
first = pd.to_datetime(lab["first_match_date"])
coh = lab[(lab["n_matches"] >= 60) & (first >= "2005-01-01") & (first <= "2016-12-31")]

players = []
for pid in coh.index:
    g = meta[meta["player_id"] == pid]
    if len(g) >= 7:
        players.append(pid)

win = pd.read_parquet(STATE_WINDOWS_PARQUET.with_name("state_windows_2005.parquet"))
win["player_id"] = win["player_id"].astype(str)
feats = feature_columns(win)
win = win.sort_values(["player_id", "end_career_match_no"])

rows = []
for pid in players:
    g = win[win["player_id"] == pid].head(7)
    if len(g) < 7:
        continue
    rows.append(g[feats].to_numpy(dtype=np.float64))
H = np.stack(rows)  # [N, 7, F]
players = players[: len(rows)]
print("players:", len(players), "| handcrafted dims:", H.shape[2])


def cv_auc_et(F, y, reps=3):
    oof = np.zeros(len(y)); cnt = np.zeros(len(y))
    F = np.nan_to_num(F, nan=0.0)
    for r in range(reps):
        skf = StratifiedKFold(5, shuffle=True, random_state=100 + r)
        for tr, te in skf.split(F, y):
            et = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=5,
                                      n_jobs=-1, random_state=42 + r)
            et.fit(F[tr], y[tr])
            oof[te] += et.predict_proba(F[te])[:, 1]; cnt[te] += 1
    return soft_auc(y, oof / cnt)


d = json.load(open(PROCESSED_DIR / "fig9_window_position.json"))
for target in ["top20", "top10"]:
    y = lab.loc[players, target].to_numpy()
    for k in range(7):
        s = cv_auc_et(H[:, k], y)                       # 单窗口手工
        c = cv_auc_et(H[:, :k + 1].mean(axis=1), y)     # 累计均值手工
        d[target][k]["et_single_soft"] = s
        d[target][k]["et_cum_soft"] = c
        print(f"{target} win{k+1}: ET single {s:.4f} | ET cum {c:.4f}")

json.dump(d, open(PROCESSED_DIR / "fig9_window_position.json", "w"), indent=1)
print("updated fig9_window_position.json")
