# ET 累计曲线·正式口径：全队列（任何 end<=x+2 窗口的球员），3x5 CV，ET 500 树，soft AUC
# 结果写回 fig13_merged_window.json 的 sliding 行（键 et_cum -> et_cum_full）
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


lab = build_labels(); lab.index = lab.index.astype(str)
first = pd.to_datetime(lab["first_match_date"])
coh = lab[(lab["n_matches"] >= 60) & (first >= "2005-01-01") & (first <= "2016-12-31")]

win = pd.read_parquet(STATE_WINDOWS_PARQUET.with_name("state_windows_2005.parquet"))
win["player_id"] = win["player_id"].astype(str)
feats = feature_columns(win)

d = json.load(open(PROCESSED_DIR / "fig13_merged_window.json"))
for row in d["sliding"]:
    x = row["end"]
    h = (win[win["end_career_match_no"] <= x + 2]
         .groupby("player_id")[feats].mean())
    pids = [p for p in coh.index if p in h.index]
    y = coh.loc[pids, "top20"].to_numpy()
    F = np.nan_to_num(h.loc[pids].to_numpy(dtype=np.float64), nan=0.0)
    oof = np.zeros(len(y)); cnt = np.zeros(len(y))
    for r in range(3):
        skf = StratifiedKFold(5, shuffle=True, random_state=100 + r)
        for tr, te in skf.split(F, y):
            et = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=5,
                                      n_jobs=-1, random_state=42 + r)
            et.fit(F[tr], y[tr])
            oof[te] += et.predict_proba(F[te])[:, 1]; cnt[te] += 1
    row["et_cum_full"] = soft_auc(y, oof / cnt)
    row["n_cum"] = len(pids)
    print(f"x={x:3d} n={len(pids)} | et_cum_full {row['et_cum_full']:.4f}", flush=True)

json.dump(d, open(PROCESSED_DIR / "fig13_merged_window.json", "w"), indent=1)
print("updated fig13_merged_window.json")
