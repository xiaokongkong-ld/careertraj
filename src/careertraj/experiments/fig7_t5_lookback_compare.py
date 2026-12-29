# T5 lookback 正式对比：L1/L2/L3(+0.7衰减) vs Elo 基线，soft AUC τ=0.1
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from careertraj.paths import PROCESSED_DIR
from careertraj.experiments.fig7_t5 import states_for, load_embeddings, H2H_COLS


def soft_auc(y, p, tau=0.1, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.where(y == 1)[0]; N = np.where(y == 0)[0]
    i = rng.choice(P, n); j = rng.choice(N, n)
    return float(np.mean(1 / (1 + np.exp(-(p[i] - p[j]) / tau))))


matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches.parquet")
z = np.load(PROCESSED_DIR / "fig7_t5_cache.npz", allow_pickle=True)
h2h = pd.DataFrame(z["h2h"], columns=H2H_COLS).fillna(0.).to_numpy()
s = np.load(PROCESSED_DIR / "fig7_t5_states.npz")
ok = s["ok"]
y = matches["A_won"].to_numpy()
year = matches["date"].dt.year
tr = (year <= 2021).to_numpy() & ok
te = (year >= 2023).to_numpy() & ok
elo = matches[["elo_diff"]].to_numpy()
ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(float)
ctx["is_bo5"] = (matches["best_of"] == 5).astype(float)
ctx = ctx.to_numpy()

# Elo 基线
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
clf.fit(elo[tr], y[tr])
print(f"Elo only | soft {soft_auc(y[te], clf.predict_proba(elo[te])[:,1]):.4f}", flush=True)

X, by_player = load_embeddings()
DIM = X.shape[1]
for n, decay in [(1, None), (2, 0.7), (3, 0.7)]:
    if n == 1:
        SA, SB = s["SA"], s["SB"]
    else:
        SA = np.zeros((len(matches), DIM), dtype=np.float32)
        SB = np.zeros_like(SA)
        for i, r in enumerate(matches.itertuples()):
            if not ok[i]:
                continue
            sa = states_for(by_player, X, r.A, int(r.kA), n, decay)
            sb = states_for(by_player, X, r.B, int(r.kB), n, decay)
            SA[i], SB[i] = sa, sb
    D = SA - SB
    F = np.hstack([D, elo, h2h, ctx])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    clf.fit(F[tr], y[tr])
    p = clf.predict_proba(F[te])[:, 1]
    print(f"L{n} decay={decay} | soft {soft_auc(y[te], p):.4f}", flush=True)
