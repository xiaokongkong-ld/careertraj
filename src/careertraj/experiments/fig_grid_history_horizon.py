"""审稿补实验 3：历史长度 × 预测距离 交叉网格（看几场 → 能预测多远）。

参照点：每名球员生涯第 60, 70, 80, ... 场（全部四个回望都够长），
要求参照点之后还有 >= 40 场（四个未来区间全部完整观测）。
标签：未来 [1-5] / [6-10] / [11-20] / [21-40] 场的胜率（互不重叠）。
特征：v11 短回望嵌入 L ∈ {5, 20, 40, 60}；基线：手工近期形态 + ExtraTrees、场地 Elo。
切分：参照日 <=2021 训练 / 2023+ 测试。指标：测试 R² + 球员聚类 bootstrap CI。
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PLAYER_MATCHES_PARQUET, PROCESSED_DIR, TABLES_DIR

log = logging.getLogger("fig_grid")

LOOKBACKS = [5, 20, 40, 60]
BINS = [(1, 5), (6, 10), (11, 20), (21, 40)]
TAG = "pretrain_v11_best"
N_BOOT = 500
rng = np.random.default_rng(0)


def build_samples() -> pd.DataFrame:
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=[
        "player_id", "career_match_no", "date", "won", "elo", "elo_surf",
        "dominance_ratio", "opp_elo"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm["date"] = pd.to_datetime(pm["date"])
    pm = pm.sort_values(["player_id", "career_match_no"])
    rows = []
    for pid, g in pm.groupby("player_id"):
        ks = g["career_match_no"].to_numpy()
        if len(ks) < 100:
            continue
        ds = g["date"].to_numpy()
        ws = g["won"].to_numpy(dtype=float)
        elo = g["elo"].to_numpy(dtype=float)
        elos = g["elo_surf"].to_numpy(dtype=float)
        dom = g["dominance_ratio"].fillna(0).to_numpy(dtype=float)
        opp = g["opp_elo"].fillna(1500).to_numpy(dtype=float)
        W = np.cumsum(np.concatenate([[0.0], ws]))
        D = np.cumsum(np.concatenate([[0.0], dom]))
        O = np.cumsum(np.concatenate([[0.0], opp]))
        for rk in range(60, int(ks.max()) - 40, 10):
            j = rk - 1  # 第 rk 场的 0 基位置（career_match_no 从 1 起连续）
            if j >= len(ks) or ks[j] != rk:
                continue
            fut = ws[rk:rk + 40]  # 第 rk+1..rk+40 场（0 基切片）
            row = {"player_id": pid, "ref_k": rk, "ref_date": ds[j],
                   "elo_ref": elo[j], "elos_ref": elos[j],
                   "wr20": (W[rk] - W[max(0, rk - 20)]) / min(20, rk),
                   "dom20": (D[rk] - D[max(0, rk - 20)]) / min(20, rk),
                   "oppo20": (O[rk] - O[max(0, rk - 20)]) / min(20, rk)}
            for bi, (a, b) in enumerate(BINS):
                row[f"y{bi}"] = fut[a - 1:b].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def load_states(samples: pd.DataFrame, L: int) -> np.ndarray:
    X = np.load(PROCESSED_DIR / f"fig7_t5_shortlook_{TAG}_n{L}.npy", mmap_mode="r")
    meta = pd.read_parquet(PROCESSED_DIR / f"fig7_t5_shortlook_{TAG}_n{L}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    idx = {(p, int(k)): i for i, (p, k) in
           enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
    d = X.shape[1]
    S = np.zeros((len(samples), d), dtype=np.float32)
    for i, (p, k) in enumerate(zip(samples["player_id"], samples["ref_k"])):
        S[i] = np.asarray(X[idx[(p, int(k))]])
    return S


def boot_r2(y, p, players, n=N_BOOT):
    u = np.unique(players)
    base = r2_score(y, p)
    stats = []
    for _ in range(n):
        samp = rng.choice(u, size=len(u), replace=True)
        m = np.isin(players, samp)
        if m.sum() < 100 or np.unique(y[m]).size < 2:
            continue
        stats.append(r2_score(y[m], p[m]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return base, lo, hi


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    samples = build_samples()
    log.info("samples=%d players=%d", len(samples), samples.player_id.nunique())
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    log.info("train=%d test=%d", is_tr.sum(), is_te.sum())
    players_te = samples["player_id"].to_numpy()[is_te]

    states = {L: load_states(samples, L) for L in LOOKBACKS}
    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref", "elos_ref"]].to_numpy()
    F_elos = samples[["elos_ref"]].to_numpy()

    out = {"n_train": int(is_tr.sum()), "n_test": int(is_te.sum()),
           "bins": [f"{a}-{b}" for a, b in BINS], "grid": {}, "baselines": {}}
    for bi, (a, b) in enumerate(BINS):
        y = samples[f"y{bi}"].to_numpy()
        ytr, yte = y[is_tr], y[is_te]
        key = f"{a}-{b}"
        out["grid"][key] = {}
        for L in LOOKBACKS:
            clf = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            clf.fit(states[L][is_tr], ytr)
            p = clf.predict(states[L][is_te])
            r2, lo, hi = boot_r2(yte, p, players_te)
            out["grid"][key][f"L{L}"] = {"r2": r2, "lo": lo, "hi": hi}
            log.info("bin %s L%d: R2=%.3f [%.3f, %.3f]", key, L, r2, lo, hi)
        et = ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=0,
                                 min_samples_leaf=5)
        et.fit(F_hand[is_tr], ytr)
        p = et.predict(F_hand[is_te])
        r2, lo, hi = boot_r2(yte, p, players_te)
        out["baselines"].setdefault(key, {})["hand_et"] = {"r2": r2, "lo": lo, "hi": hi}
        log.info("bin %s hand+ET: R2=%.3f [%.3f, %.3f]", key, r2, lo, hi)
        clf = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        clf.fit(F_elos[is_tr], ytr)
        p = clf.predict(F_elos[is_te])
        r2, lo, hi = boot_r2(yte, p, players_te)
        out["baselines"][key]["elo_surf"] = {"r2": r2, "lo": lo, "hi": hi}
        log.info("bin %s elo_surf: R2=%.3f [%.3f, %.3f]", key, r2, lo, hi)

    (TABLES_DIR / "fig_grid_history_horizon.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig_grid_history_horizon.json")


if __name__ == "__main__":
    main()
