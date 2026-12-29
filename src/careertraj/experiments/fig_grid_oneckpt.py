"""一权重三任务（one-checkpoint）实验：T3 网格 + 6 个月口径。

用严格隔离编码器（pretrain_v18_dual_hoxp_{s42,s123,s2024}_best，T1 评估球员
全部移出预训练语料、截至 2021 年底）的网格状态做 T3，证明同一个发布权重
可直接服务 T1（已有）+ T2 + T3。
集成方式：三个种子各自训 Ridge，测试集预测取平均（种子间嵌入空间不对齐，
不能平均向量）。
输出 results/tables/fig_grid_oneckpt.json 和 fig_grid_time6mo_oneckpt.json
"""
from __future__ import annotations

import itertools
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
from .fig_grid_history_horizon import BINS, build_samples
from .fig_grid_time6mo_v18main import build_samples_time

log = logging.getLogger("fig_grid_oneckpt")
N_BOOT = 500
SEEDS = ["s42", "s123", "s2024"]


def load_states(samples: pd.DataFrame, tag: str) -> np.ndarray:
    X = np.load(PROCESSED_DIR / f"{tag}.npy", mmap_mode="r")
    meta = pd.read_parquet(PROCESSED_DIR / f"{tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    idx = {(p, int(k)): i for i, (p, k) in
           enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
    S = np.zeros((len(samples), X.shape[1]), dtype=np.float32)
    miss = 0
    for i, (p, k) in enumerate(zip(samples["player_id"], samples["ref_k"])):
        j = idx.get((p, int(k)))
        if j is None:
            miss += 1
            continue
        S[i] = np.asarray(X[j])
    if miss:
        log.warning("%s missing states: %d/%d", tag, miss, len(samples))
    return S


def ridge_preds(S, is_tr, is_te, ytr):
    clf = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    clf.fit(S[is_tr], ytr)
    return clf.predict(S[is_te])


def evaluate(preds, yte, players_te, rng, out_key_pairs):
    upl = np.unique(players_te)
    boot = {m: [] for m in preds}
    for _ in range(N_BOOT):
        samp = rng.choice(upl, size=len(upl), replace=True)
        m = np.isin(players_te, samp)
        if m.sum() < 100 or np.std(yte[m]) < 1e-6:
            continue
        for name in preds:
            boot[name].append(r2_score(yte[m], preds[name][m]))
    models, deltas = {}, {}
    for name in preds:
        arr = np.array(boot[name])
        models[name] = {"r2": float(r2_score(yte, preds[name])),
                        "lo": float(np.percentile(arr, 2.5)),
                        "hi": float(np.percentile(arr, 97.5))}
    for a, b in out_key_pairs:
        d = np.array(boot[a]) - np.array(boot[b])
        deltas[f"{a}-{b}"] = {"mean": float(d.mean()),
                              "lo": float(np.percentile(d, 2.5)),
                              "hi": float(np.percentile(d, 97.5)),
                              "p_pos": float((d > 0).mean())}
    return models, deltas


def seed_ensemble_pred(samples, is_tr, is_te, ytr):
    """三个隔离种子各自的 Ridge 预测平均；同时返回单种子预测。"""
    per_seed, ens = {}, None
    for sd in SEEDS:
        S = load_states(samples, f"grid_states_pretrain_v18_dual_hoxp_{sd}_best")
        p = ridge_preds(S, is_tr, is_te, ytr)
        per_seed[f"hoxp_{sd}"] = p
        ens = p if ens is None else ens + p
    per_seed["ours"] = ens / len(SEEDS)
    return per_seed


def run_matchbins(rng):
    samples = build_samples()
    samples["player_id"] = samples["player_id"].astype(str)
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    players_te = samples["player_id"].to_numpy()[is_te]
    log.info("[bins] samples=%d train=%d test=%d", len(samples), is_tr.sum(), is_te.sum())
    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref", "elos_ref"]].to_numpy()
    F_elo = samples[["elo_ref"]].to_numpy()

    out = {"n_train": int(is_tr.sum()), "n_test": int(is_te.sum()),
           "bins": [f"{a}-{b}" for a, b in BINS], "models": {}, "paired_delta": {}}
    for bi, (a, b) in enumerate(BINS):
        key = f"{a}-{b}"
        y = samples[f"y{bi}"].to_numpy()
        ytr, yte = y[is_tr], y[is_te]
        preds = seed_ensemble_pred(samples, is_tr, is_te, ytr)
        et = ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=0,
                                 min_samples_leaf=5)
        et.fit(F_hand[is_tr], ytr)
        preds["hand"] = et.predict(F_hand[is_te])
        re_elo = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        re_elo.fit(F_elo[is_tr], ytr)
        preds["elo"] = re_elo.predict(F_elo[is_te])

        models, deltas = evaluate(preds, yte, players_te, rng,
                                  [("ours", "hand"), ("ours", "elo")])
        out["models"][key] = models
        out["paired_delta"][key] = deltas
        log.info("[bins %s] ours=%.3f hand=%.3f elo=%.3f", key,
                 models["ours"]["r2"], models["hand"]["r2"], models["elo"]["r2"])
    (TABLES_DIR / "fig_grid_oneckpt.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig_grid_oneckpt.json")


def run_time6mo(rng):
    samples = build_samples_time()
    samples["player_id"] = samples["player_id"].astype(str)
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    players_te = samples["player_id"].to_numpy()[is_te]
    log.info("[6mo] samples=%d train=%d test=%d", len(samples), is_tr.sum(), is_te.sum())
    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref", "elos_ref"]].to_numpy()
    F_elo = samples[["elo_ref"]].to_numpy()
    y = samples["y"].to_numpy()
    ytr, yte = y[is_tr], y[is_te]

    preds = seed_ensemble_pred(samples, is_tr, is_te, ytr)
    et = ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=0,
                             min_samples_leaf=5)
    et.fit(F_hand[is_tr], ytr)
    preds["hand"] = et.predict(F_hand[is_te])
    re_elo = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    re_elo.fit(F_elo[is_tr], ytr)
    preds["elo"] = re_elo.predict(F_elo[is_te])

    models, deltas = evaluate(preds, yte, players_te, rng,
                              [("ours", "hand"), ("ours", "elo")])
    out = {"days": 183, "n_train": int(is_tr.sum()), "n_test": int(is_te.sum()),
           "models": models, "paired_delta": deltas}
    log.info("[6mo] ours=%.3f hand=%.3f elo=%.3f",
             models["ours"]["r2"], models["hand"]["r2"], models["elo"]["r2"])
    (TABLES_DIR / "fig_grid_time6mo_oneckpt.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig_grid_time6mo_oneckpt.json")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(0)
    run_matchbins(rng)
    run_time6mo(rng)


if __name__ == "__main__":
    main()
