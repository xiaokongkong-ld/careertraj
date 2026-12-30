"""T3 three-seed prediction-ensemble evaluation (joint arm, hoxp seeds).

Mirrors the protocols of fig_grid_v18main (match bins) and
fig_grid_time6mo_v18main (6-month horizon), but averages the per-seed
predictions of the three hoxp checkpoints before scoring, matching the
paper's ensemble definition for T1/T2.
"""
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import careertraj.experiments.fig_grid_v18main as G
import careertraj.experiments.fig_grid_time6mo_v18main as T

log = logging.getLogger("t3_ens")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

SEEDS = ["s42", "s123", "s2024"]
TAGS = [f"grid_states_pretrain_v18_dual_hoxp_{s}_best" for s in SEEDS]
from careertraj.paths import TABLES_DIR

OUT = TABLES_DIR


def ens_states(samples, load_states):
    mats = []
    for tag in TAGS:
        mats.append(load_states(samples, tag))
    return mats  # list of (n, d)


def run_bins():
    samples = G.build_samples()
    samples["player_id"] = samples["player_id"].astype(str)
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    log.info("bins: samples=%d train=%d test=%d", len(samples), is_tr.sum(), is_te.sum())
    players_te = samples["player_id"].to_numpy()[is_te]
    upl = np.unique(players_te)
    rng = np.random.default_rng(0)
    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref", "elos_ref"]].to_numpy()
    F_elo = samples[["elo_ref"]].to_numpy()

    out = {"seeds": SEEDS, "protocol": "per-seed ridge predictions averaged",
           "models": {}, "paired_delta": {}}
    for bi, (a, b) in enumerate(G.BINS):
        key = f"{a}-{b}"
        y = samples[f"y{bi}"].to_numpy()
        ytr, yte = y[is_tr], y[is_te]
        preds = {}
        per_seed = []
        for tag in TAGS:
            S = G.load_states(samples, tag)
            clf = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            clf.fit(S[is_tr], ytr)
            per_seed.append(clf.predict(S[is_te]))
        preds["joint_ens"] = np.mean(per_seed, axis=0)
        et = ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=0,
                                 min_samples_leaf=5)
        et.fit(F_hand[is_tr], ytr)
        preds["hand"] = et.predict(F_hand[is_te])
        re_elo = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        re_elo.fit(F_elo[is_tr], ytr)
        preds["elo"] = re_elo.predict(F_elo[is_te])
        boot = {m: [] for m in preds}
        rows_by_p = {}
        for i, p in enumerate(players_te):
            rows_by_p.setdefault(p, []).append(i)
        for _ in range(G.N_BOOT):
            samp = rng.choice(upl, size=len(upl), replace=True)
            idx = np.concatenate([rows_by_p[p] for p in samp])
            if len(idx) < 100 or np.std(yte[idx]) < 1e-6:
                continue
            for name in preds:
                boot[name].append(r2_score(yte[idx], preds[name][idx]))
        row = {}
        for name in preds:
            arr = np.array(boot[name])
            row[name] = {"r2": float(r2_score(yte, preds[name])),
                         "lo": float(np.percentile(arr, 2.5)),
                         "hi": float(np.percentile(arr, 97.5))}
        for other in ("hand", "elo"):
            d = np.array(boot["joint_ens"]) - np.array(boot[other])
            out["paired_delta"].setdefault(f"joint_ens-{other}", {})[key] = {
                "mean": float(d.mean()),
                "lo": float(np.percentile(d, 2.5)),
                "hi": float(np.percentile(d, 97.5)),
                "p_pos": float((d > 0).mean())}
        out["models"][key] = row
        log.info("bin %s ens R2=%.4f [%.4f, %.4f] hand %.4f elo %.4f", key,
                 row["joint_ens"]["r2"], row["joint_ens"]["lo"],
                 row["joint_ens"]["hi"], row["hand"]["r2"], row["elo"]["r2"])
    (OUT / "fig_grid_joint_ens.json").write_text(json.dumps(out, indent=1))


def load_states_time(samples: pd.DataFrame, tag: str) -> np.ndarray:
    """Mirror the inline state loading in fig_grid_time6mo_v18main.main."""
    from careertraj.paths import PROCESSED_DIR
    S_all = np.asarray(np.load(PROCESSED_DIR / f"{tag}.npy", mmap_mode="r"))
    meta = pd.read_parquet(PROCESSED_DIR / f"{tag}_meta.parquet")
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
    log.info("6mo %s missing states: %d/%d", tag, miss, len(samples))
    return S


def run_6mo():
    samples = T.build_samples_time()
    samples["player_id"] = samples["player_id"].astype(str)
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    log.info("6mo: samples=%d train=%d test=%d", len(samples), is_tr.sum(), is_te.sum())
    players_te = samples["player_id"].to_numpy()[is_te]
    upl = np.unique(players_te)
    rng = np.random.default_rng(0)
    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref", "elos_ref"]].to_numpy()
    F_elo = samples[["elo_ref"]].to_numpy()
    y = samples["y"].to_numpy()
    ytr, yte = y[is_tr], y[is_te]

    per_seed = []
    for tag in TAGS:
        S = load_states_time(samples, tag)
        clf = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        clf.fit(S[is_tr], ytr)
        per_seed.append(clf.predict(S[is_te]))
    preds = {"joint_ens": np.mean(per_seed, axis=0)}
    et = ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=0,
                             min_samples_leaf=5)
    et.fit(F_hand[is_tr], ytr)
    preds["hand"] = et.predict(F_hand[is_te])
    r = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    r.fit(F_elo[is_tr], ytr)
    preds["elo"] = r.predict(F_elo[is_te])
    boot = {m: [] for m in preds}
    rows_by_p = {}
    for i, p in enumerate(players_te):
        rows_by_p.setdefault(p, []).append(i)
    for _ in range(T.N_BOOT):
        samp = rng.choice(upl, size=len(upl), replace=True)
        idx = np.concatenate([rows_by_p[p] for p in samp])
        if len(idx) < 100 or np.std(yte[idx]) < 1e-6:
            continue
        for name in preds:
            boot[name].append(r2_score(yte[idx], preds[name][idx]))
    out = {"seeds": SEEDS, "protocol": "per-seed ridge predictions averaged",
           "models": {}, "paired_delta": {}}
    for name in preds:
        arr = np.array(boot[name])
        out["models"][name] = {"r2": float(r2_score(yte, preds[name])),
                               "lo": float(np.percentile(arr, 2.5)),
                               "hi": float(np.percentile(arr, 97.5))}
    for other in ("hand", "elo"):
        d = np.array(boot["joint_ens"]) - np.array(boot[other])
        out["paired_delta"][f"joint_ens-{other}"] = {
            "mean": float(d.mean()), "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5)),
            "p_pos": float((d > 0).mean())}
    log.info("6mo ens R2=%.4f [%.4f, %.4f] hand %.4f elo %.4f",
             out["models"]["joint_ens"]["r2"], out["models"]["joint_ens"]["lo"],
             out["models"]["joint_ens"]["hi"], out["models"]["hand"]["r2"],
             out["models"]["elo"]["r2"])
    (OUT / "fig_grid_time6mo_joint_ens.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    run_bins()
    run_6mo()
    print("T3_ENS_DONE")
