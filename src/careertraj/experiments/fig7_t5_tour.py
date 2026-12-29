"""T5 分巡回赛：ATP / WTA 分别训练、分别评估（口径同 fig7_t5_stats）。"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PLAYER_MATCHES_PARQUET, PROCESSED_DIR, TABLES_DIR
from .fig6_t1 import encompassing_test, paired_bootstrap_auc_diff
from .fig7_t5 import load_embeddings, states_for

log = logging.getLogger("fig7_t5_tour")


def soft_auc(y, p, tau=0.1, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.where(y == 1)[0]; N = np.where(y == 0)[0]
    i = rng.choice(P, n); j = rng.choice(N, n)
    return float(np.mean(1 / (1 + np.exp(-(p[i] - p[j]) / tau))))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches.parquet")
    z = np.load(PROCESSED_DIR / "fig7_t5_cache.npz", allow_pickle=True)
    h2h_f = np.nan_to_num(z["h2h"].astype(np.float32))
    zs = np.load(PROCESSED_DIR / "fig7_t5_states.npz")
    ok = zs["ok"]
    y = matches["A_won"].to_numpy()
    year = matches["date"].dt.year

    # 选手 -> tour（取该选手出现最多的 tour）
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=["player_id", "tour"])
    tour_map = (pm.assign(player_id=pm["player_id"].astype(str))
                .groupby("player_id")["tour"]
                .agg(lambda s: s.mode().iloc[0]))
    matches["tour"] = matches["A"].map(tour_map)
    log.info("tour counts: %s", matches["tour"].value_counts().to_dict())

    ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(np.float32)
    ctx["is_bo5"] = (matches["best_of"] == 5).astype(np.float32)
    elo_f = matches[["elo_diff"]].to_numpy()

    X, by_player = load_embeddings()
    d = X.shape[1]
    SA = np.zeros((len(matches), d), dtype=np.float32)
    SB = np.zeros_like(SA)
    for i, r in enumerate(matches.itertuples()):
        if not ok[i]:
            continue
        SA[i] = states_for(by_player, X, r.A, int(r.kA), 3)
        SB[i] = states_for(by_player, X, r.B, int(r.kB), 3)
    D = SA - SB
    F_ours = np.hstack([D, elo_f, h2h_f, ctx.to_numpy()])

    rng = np.random.default_rng(777)
    out = {}
    for tour in ("ATP", "WTA"):
        tmask = (matches["tour"] == tour).to_numpy()
        tr = ok & (year <= 2021).to_numpy() & tmask
        te = ok & (year >= 2023).to_numpy() & tmask
        row = {"n_train": int(tr.sum()), "n_test": int(te.sum())}
        clf_e = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=2000, C=1.0))
        clf_o = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=2000, C=0.1))
        clf_e.fit(elo_f[tr], y[tr])
        clf_o.fit(F_ours[tr], y[tr])
        p_e = clf_e.predict_proba(elo_f[te])[:, 1]
        p_o = clf_o.predict_proba(F_ours[te])[:, 1]
        yt = y[te]
        row["elo"] = {"auc": float(roc_auc_score(yt, p_e)),
                      "soft_auc": soft_auc(yt, p_e),
                      "logloss": float(log_loss(yt, np.clip(p_e, 1e-7, 1-1e-7)))}
        row["ours"] = {"auc": float(roc_auc_score(yt, p_o)),
                       "soft_auc": soft_auc(yt, p_o),
                       "logloss": float(log_loss(yt, np.clip(p_o, 1e-7, 1-1e-7)))}
        row["boot_ours_minus_elo"] = paired_bootstrap_auc_diff(yt, p_o, p_e, rng, 2000)
        row["encompassing"] = encompassing_test(yt, p_e, p_o, rng, 1000)
        out[tour] = row
        log.info("%s: elo %.4f/%.4f | ours %.4f/%.4f | enc %.3f sig=%s",
                 tour, row["elo"]["auc"], row["elo"]["logloss"],
                 row["ours"]["auc"], row["ours"]["logloss"],
                 row["encompassing"]["embed_coef_mean"],
                 row["encompassing"]["significant"])

    (TABLES_DIR / "fig7_t5_tour.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
