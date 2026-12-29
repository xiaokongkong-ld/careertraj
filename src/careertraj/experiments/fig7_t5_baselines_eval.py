# T5 全基线 soft AUC 对比：Elo 系 + H2H + 我们的冻结/微调（test = ok & 2023+, n=14,497）
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from careertraj.paths import PROCESSED_DIR, TABLES_DIR
from careertraj.experiments.fig7_t5 import H2H_COLS
from careertraj.experiments.fig7_t5_finetune import soft_auc, surface_elo_diff

matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches.parquet")
z = np.load(PROCESSED_DIR / "fig7_t5_cache.npz", allow_pickle=True)
h2h = pd.DataFrame(z["h2h"], columns=H2H_COLS).fillna(0.0).to_numpy()
ok = np.load(PROCESSED_DIR / "fig7_t5_states.npz")["ok"]
y = matches["A_won"].to_numpy()
year = matches["date"].dt.year.to_numpy()
tr = ok & (year <= 2021)
te = ok & (year >= 2023)
elo = matches[["elo_diff"]].to_numpy()
surf = surface_elo_diff(matches)[:, None]
ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(float)
ctx["is_bo5"] = (matches["best_of"] == 5).astype(float)
ctx = ctx.to_numpy()


def run(F, tag, C=1.0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=C))
    clf.fit(F[tr], y[tr])
    p = clf.predict_proba(F[te])[:, 1]
    print(f"{tag:34s} soft {soft_auc(y[te], p):.4f}", flush=True)


run(elo, "Elo")
run(np.hstack([elo, surf]), "Elo + surface Elo")
run(np.hstack([elo, h2h]), "Elo + H2H")
run(np.hstack([elo, surf, h2h]), "Elo + surface Elo + H2H")
run(h2h, "H2H only")

pz = TABLES_DIR / "fig7_t5_ft_surfelo_preds.npz"
if pz.exists():
    d = np.load(pz)
    print(f"{'ours frozen (D+elo+surf+h2h+ctx)':34s} soft {soft_auc(d['y'], d['p_frozen']):.4f}")
    print(f"{'ours finetune last2 + swap-aug':34s} soft {soft_auc(d['y'], d['p_finetune']):.4f}")
else:
    print("(finetune preds not ready yet)")
