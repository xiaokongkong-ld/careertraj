"""T5 统计验收：LR 头 embed+elo_L3 vs 纯 elo，配对 bootstrap + encompassing。

复用 fig7_t5 的缓存特征，重训两个 LR（秒级），在 test_ok 上检验。
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, TABLES_DIR
from .fig6_t1 import encompassing_test, paired_bootstrap_auc_diff
from .fig7_t5 import load_embeddings, states_for

log = logging.getLogger("fig7_t5_stats")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches.parquet")
    z = np.load(PROCESSED_DIR / "fig7_t5_cache.npz", allow_pickle=True)
    h2h_f = np.nan_to_num(z["h2h"].astype(np.float32))
    zs = np.load(PROCESSED_DIR / "fig7_t5_states.npz")
    ok = zs["ok"]
    y = matches["A_won"].to_numpy()
    year = matches["date"].dt.year
    is_tr = (year <= 2021).to_numpy() & ok
    is_te = (year >= 2023).to_numpy() & ok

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
    F_elo = elo_f

    is_va = (year == 2022).to_numpy() & ok
    clf_e = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    clf_o = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    clf_e.fit(F_elo[is_tr], y[is_tr])
    clf_o.fit(F_ours[is_tr], y[is_tr])
    p_elo = clf_e.predict_proba(F_elo[is_te])[:, 1]
    p_ours = clf_o.predict_proba(F_ours[is_te])[:, 1]
    yte = y[is_te]

    # ---- 校准：val(2022) 保序回归，把两个模型拉到同一标尺 ----
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import brier_score_loss, log_loss
    pv_elo = clf_e.predict_proba(F_elo[is_va])[:, 1]
    pv_ours = clf_o.predict_proba(F_ours[is_va])[:, 1]
    yva = y[is_va]
    iso_e = IsotonicRegression(out_of_bounds="clip").fit(pv_elo, yva)
    iso_o = IsotonicRegression(out_of_bounds="clip").fit(pv_ours, yva)
    pc_elo = np.clip(iso_e.predict(p_elo), 1e-7, 1 - 1e-7)
    pc_ours = np.clip(iso_o.predict(p_ours), 1e-7, 1 - 1e-7)

    def ecf(y_, p_, n_bins=10):
        """期望校准误差 ECE。"""
        bins = np.quantile(p_, np.linspace(0, 1, n_bins + 1))
        bins[0], bins[-1] = 0.0, 1.0
        e = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p_ >= lo) & (p_ <= hi)
            if m.sum():
                e += m.mean() * abs(y_[m].mean() - p_[m].mean())
        return float(e)

    calib = {
        "elo": {"raw": {"logloss": float(log_loss(yte, np.clip(p_elo, 1e-7, 1-1e-7))),
                        "brier": float(brier_score_loss(yte, p_elo)),
                        "ece": ecf(yte, p_elo)},
                "calibrated": {"logloss": float(log_loss(yte, pc_elo)),
                               "brier": float(brier_score_loss(yte, pc_elo)),
                               "ece": ecf(yte, pc_elo)}},
        "ours": {"raw": {"logloss": float(log_loss(yte, np.clip(p_ours, 1e-7, 1-1e-7))),
                         "brier": float(brier_score_loss(yte, p_ours)),
                         "ece": ecf(yte, p_ours)},
                 "calibrated": {"logloss": float(log_loss(yte, pc_ours)),
                                "brier": float(brier_score_loss(yte, pc_ours)),
                                "ece": ecf(yte, pc_ours)}},
    }

    rng = np.random.default_rng(777)
    out = {
        "n_test": int(len(yte)),
        "auc_elo": float(roc_auc_score(yte, p_elo)),
        "auc_ours": float(roc_auc_score(yte, p_ours)),
        "calibration": calib,
        "bootstrap_ours_minus_elo": paired_bootstrap_auc_diff(
            yte, p_ours, p_elo, rng, 2000),
        "encompassing_ours_vs_elo": encompassing_test(yte, p_elo, p_ours, rng, 1000),
    }
    np.savez(TABLES_DIR / "fig7_t5_test_preds.npz", y=yte, p_elo=p_elo, p_ours=p_ours)
    (TABLES_DIR / "fig7_t5_stats.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
