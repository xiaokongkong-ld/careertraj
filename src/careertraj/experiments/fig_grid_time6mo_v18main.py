"""日历口径外推任务：L=60 回望状态 → 未来 6 个月胜率。

与 fig_grid_history_horizon 同样本点（player, ref_k），但目标改为
y = ref_date 之后 183 天内的比赛胜率（至少 5 场，否则剔除）。
模型：v15 网格状态 + Ridge；对照：手工 ET、Elo（elo_ref 单特征 Ridge）。
500 次球员级配对 bootstrap。输出 fig_grid_time6mo_v18main.json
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

from ..paths import PROCESSED_DIR, TABLES_DIR
from .fig_grid_history_horizon import PLAYER_MATCHES_PARQUET

log = logging.getLogger("fig_grid_time6mo")
N_BOOT = 500
DAYS = 183
MIN_FUT = 5
GRID_STATES = "grid_states_pretrain_v18_dual_main_best"


def build_samples_time() -> pd.DataFrame:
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
            j = rk - 1
            if j >= len(ks) or ks[j] != rk:
                continue
            d0 = ds[j]
            fut = (ds > d0) & (ds <= d0 + np.timedelta64(DAYS, "D"))
            if fut.sum() < MIN_FUT:
                continue
            rows.append({"player_id": pid, "ref_k": rk, "ref_date": d0,
                         "elo_ref": elo[j], "elos_ref": elos[j],
                         "wr20": (W[rk] - W[max(0, rk - 20)]) / min(20, rk),
                         "dom20": (D[rk] - D[max(0, rk - 20)]) / min(20, rk),
                         "oppo20": (O[rk] - O[max(0, rk - 20)]) / min(20, rk),
                         "n_fut": int(fut.sum()),
                         "y": float(ws[fut].mean())})
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(0)
    samples = build_samples_time()
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    log.info("samples=%d train=%d test=%d | mean n_fut=%.0f",
             len(samples), is_tr.sum(), is_te.sum(), samples["n_fut"].mean())
    players_te = samples["player_id"].to_numpy()[is_te]
    upl = np.unique(players_te)

    S_all = np.asarray(np.load(PROCESSED_DIR / f"{GRID_STATES}.npy",
                               mmap_mode="r"))
    meta = pd.read_parquet(PROCESSED_DIR / f"{GRID_STATES}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    idx = {(p, int(k)): i for i, (p, k) in
           enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
    S = np.zeros((len(samples), S_all.shape[1]), dtype=np.float32)
    miss = 0
    for i, (p, k) in enumerate(zip(samples["player_id"], samples["ref_k"])):
        j = idx.get((p, int(k)))
        if j is None:
            miss += 1
            continue
        S[i] = np.asarray(S_all[j])
    log.info("missing states: %d/%d", miss, len(samples))

    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref",
                      "elos_ref"]].to_numpy()
    F_elo = samples[["elo_ref"]].to_numpy()
    y = samples["y"].to_numpy()
    ytr, yte = y[is_tr], y[is_te]

    preds = {}
    clf = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    clf.fit(S[is_tr], ytr)
    preds["v16"] = clf.predict(S[is_te])
    et = ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=0,
                             min_samples_leaf=5)
    et.fit(F_hand[is_tr], ytr)
    preds["hand"] = et.predict(F_hand[is_te])
    r = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    r.fit(F_elo[is_tr], ytr)
    preds["elo"] = r.predict(F_elo[is_te])

    boot = {m: [] for m in preds}
    # M5-4 修正：按球员索引重采样并保留重复（np.isin 布尔掩码会丢弃
    # 重复抽样、把 CI 人为压窄；真正的 cluster bootstrap 要保留重复行）
    rows_by_p: dict[str, list[int]] = {}
    for i, p in enumerate(players_te):
        rows_by_p.setdefault(p, []).append(i)
    for _ in range(N_BOOT):
        samp = rng.choice(upl, size=len(upl), replace=True)
        idx = np.concatenate([rows_by_p[p] for p in samp])
        if len(idx) < 100 or np.std(yte[idx]) < 1e-6:
            continue
        for name in preds:
            boot[name].append(r2_score(yte[idx], preds[name][idx]))
    out = {"days": DAYS, "n_train": int(is_tr.sum()),
           "n_test": int(is_te.sum()), "models": {}, "paired_delta": {}}
    for name in preds:
        arr = np.array(boot[name])
        out["models"][name] = {"r2": float(r2_score(yte, preds[name])),
                               "lo": float(np.percentile(arr, 2.5)),
                               "hi": float(np.percentile(arr, 97.5))}
        log.info("%s R2=%.3f [%.3f, %.3f]", name, out["models"][name]["r2"],
                 out["models"][name]["lo"], out["models"][name]["hi"])
    for pair in (("v16", "hand"), ("v16", "elo"), ("hand", "elo")):
        d = np.array(boot[pair[0]]) - np.array(boot[pair[1]])
        out["paired_delta"][f"{pair[0]}-{pair[1]}"] = {
            "mean": float(d.mean()), "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5)),
            "p_pos": float((d > 0).mean())}
        log.info("Δ %s-%s: %+.4f [%.4f, %.4f] P(>0)=%.2f", pair[0], pair[1],
                 d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5),
                 (d > 0).mean())
    (TABLES_DIR / "fig_grid_time6mo_v18main.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig_grid_time6mo_v18main.json")


if __name__ == "__main__":
    main()
