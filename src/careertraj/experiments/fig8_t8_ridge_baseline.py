"""审稿补实验 #9：T8 增补"聚合手工特征 + Ridge"基线 + 球员聚类 bootstrap 不确定度。

在论文表 3 的相同样本/切分上（fig8_t8_samples.parquet，<=2021 训练 / 2023+ 测试）：
- hand_ridge：[wr20, dom20, oppo20, elo, elo_surf] + Ridge —— 检验增益来自表征而非读出
- 每个模型 R2 的 500 次球员级聚类 bootstrap 95% 区间
输出 results/tables/fig8_t8_ridge_ci.json
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from careertraj.paths import PLAYER_MATCHES_PARQUET, PROCESSED_DIR, TABLES_DIR  # noqa: E402
from careertraj.experiments.fig7_t5 import load_embeddings, states_for  # noqa: E402

log = logging.getLogger("fig8_t8_ridge_ci")
HORIZONS = [3, 6, 12]
N_BOOT = 500


def add_hand_features(samples: pd.DataFrame) -> pd.DataFrame:
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=[
        "player_id", "career_match_no", "won", "elo_surf",
        "dominance_ratio", "opp_elo"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm = pm.sort_values(["player_id", "career_match_no"])
    feats = {}
    for pid, g in pm.groupby("player_id"):
        ws = g["won"].to_numpy(dtype=float)
        dom = g["dominance_ratio"].fillna(0).to_numpy(dtype=float)
        opp = g["opp_elo"].fillna(1500).to_numpy(dtype=float)
        elos = g["elo_surf"].to_numpy(dtype=float)
        ks = g["career_match_no"].to_numpy()
        W = np.cumsum(np.concatenate([[0.0], ws]))
        D = np.cumsum(np.concatenate([[0.0], dom]))
        O = np.cumsum(np.concatenate([[0.0], opp]))
        pos = {int(k): i for i, k in enumerate(ks)}
        feats[pid] = (pos, W, D, O, elos)
    dom20 = np.full(len(samples), np.nan)
    oppo20 = np.full(len(samples), np.nan)
    elos_ref = np.full(len(samples), np.nan)
    for i, (pid, rk) in enumerate(zip(samples["player_id"], samples["ref_k"])):
        f = feats.get(pid)
        if f is None:
            continue
        pos, W, D, O, elos = f
        j = pos.get(int(rk))
        if j is None:
            continue
        rk = int(rk)
        dom20[i] = (D[rk] - D[max(0, rk - 20)]) / min(20, rk)
        oppo20[i] = (O[rk] - O[max(0, rk - 20)]) / min(20, rk)
        elos_ref[i] = elos[j]
    samples = samples.copy()
    samples["dom20"] = dom20
    samples["oppo20"] = oppo20
    samples["elos_ref"] = elos_ref
    return samples


def boot_ci(y, p, players, rng, n_boot=N_BOOT):
    """球员级聚类 bootstrap 的 R2 95% 区间。"""
    upl = np.unique(players)
    r2s = []
    for _ in range(n_boot):
        draw = rng.choice(upl, size=len(upl), replace=True)
        mask = np.isin(players, draw)
        if mask.sum() < 50 or np.std(y[mask]) < 1e-6:
            continue
        r2s.append(r2_score(y[mask], p[mask]))
    lo, hi = np.percentile(r2s, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(0)
    samples = pd.read_parquet(PROCESSED_DIR / "fig8_t8_samples.parquet")
    samples = add_hand_features(samples)

    X, by_player = load_embeddings()
    d = X.shape[1]
    S = np.zeros((len(samples), d), dtype=np.float32)
    ok = np.zeros(len(samples), bool)
    for i, r in enumerate(samples.itertuples()):
        s = states_for(by_player, X, r.player_id, int(r.ref_k) + 1, 2)  # L=2（表 3 最优）
        if s is not None:
            S[i] = s; ok[i] = True
    log.info("state coverage %.3f", ok.mean())

    year = samples["ref_date"].dt.year
    is_tr = ((year <= 2021) & ok).to_numpy()
    is_te = ((year >= 2023) & ok).to_numpy()

    F_hand = samples[["wr20_ref", "dom20", "oppo20", "elo_ref", "elos_ref"]].to_numpy()
    models = {
        "state_L2": (S, 10.0),
        "hand_ridge": (np.nan_to_num(F_hand), 1.0),
        "elo": (samples[["elo_ref"]].to_numpy(), 1.0),
        "wr20": (samples[["wr20_ref"]].to_numpy(), 1.0),
    }
    out = {}
    for H in HORIZONS:
        y = samples[f"y{H}"].to_numpy()
        valid = ~np.isnan(y)
        tr, te = is_tr & valid, is_te & valid
        yt, pl_te = y[te], samples["player_id"].to_numpy()[te]
        row = {"n_test": int(te.sum())}
        for name, (F, alpha) in models.items():
            clf = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            clf.fit(np.nan_to_num(F[tr]), y[tr])
            p = clf.predict(np.nan_to_num(F[te]))
            r2 = float(r2_score(yt, p))
            lo, hi = boot_ci(yt, p, pl_te, rng)
            row[name] = {"r2": r2, "lo": lo, "hi": hi}
            log.info("H%dm %-10s R2=%.3f [%.3f, %.3f]", H, name, r2, lo, hi)
        out[f"H{H}"] = row

    (TABLES_DIR / "fig8_t8_ridge_ci.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
