"""网格任务动力学特征实验：回归特征加入速度/加速度场。

特征组合（每样本点）：
  s        状态向量（512d）
  s+v+a    [s, v_φ(s), a_φ(s)]（1536d）
协议与 fig_grid_ablation 完全一致：同样本、同切分（<=2021 训练 / 2023+ 测试）、
Ridge(alpha=10) + 手工 ET，500 次球员级配对 bootstrap，报告成对差。
输出 results/tables/fig_grid_dynfeat_dyn2.json
"""
from __future__ import annotations

import itertools
import json
import logging

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, RESULTS_DIR, TABLES_DIR
from ..pretrain_v14 import DynamicalDriftPredictor
from .fig_grid_history_horizon import BINS, build_samples

log = logging.getLogger("fig_grid_dynfeat")
N_BOOT = 500
CKPT = "pretrain_v14_dyn2_t2021_best"
GRID_STATES = "grid_states_pretrain_v14_dyn2_t2021_best"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(0)
    samples = build_samples()
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    players_te = samples["player_id"].to_numpy()[is_te]
    upl = np.unique(players_te)

    S = np.asarray(np.load(PROCESSED_DIR / f"{GRID_STATES}.npy",
                           mmap_mode="r"))
    meta = pd_read_grid()
    idx = {(p, int(k)): i for i, (p, k) in
           enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
    rows = np.array([idx[(p, int(k))] for p, k in
                     zip(samples["player_id"], samples["ref_k"])])
    S = S[rows]

    ckpt = torch.load(RESULTS_DIR / "checkpoints" / f"{CKPT}.pt",
                      map_location="cpu", weights_only=False)
    pred = DynamicalDriftPredictor(512)
    pred.load_state_dict(ckpt["predictor"])
    pred.eval()
    with torch.no_grad():
        v, a = pred.net(torch.from_numpy(S)).chunk(2, dim=-1)
    SVA = np.hstack([S, v.numpy(), a.numpy()])
    log.info("features: s=%s, s+v+a=%s", S.shape, SVA.shape)

    feats = {"s": S, "s+v+a": SVA}
    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref",
                      "elos_ref"]].to_numpy()

    out = {"n_train": int(is_tr.sum()), "n_test": int(is_te.sum()),
           "bins": [f"{a_}-{b_}" for a_, b_ in BINS],
           "models": {}, "paired_delta": {}}
    for bi, (a_, b_) in enumerate(BINS):
        key = f"{a_}-{b_}"
        y = samples[f"y{bi}"].to_numpy()
        ytr, yte = y[is_tr], y[is_te]

        preds = {}
        for name, F in feats.items():
            clf = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            clf.fit(F[is_tr], ytr)
            preds[name] = clf.predict(F[is_te])
        et = ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=0,
                                 min_samples_leaf=5)
        et.fit(F_hand[is_tr], ytr)
        preds["hand"] = et.predict(F_hand[is_te])

        models = list(preds)
        boot = {m: [] for m in models}
        for _ in range(N_BOOT):
            samp = rng.choice(upl, size=len(upl), replace=True)
            m = np.isin(players_te, samp)
            if m.sum() < 100 or np.std(yte[m]) < 1e-6:
                continue
            for name in models:
                boot[name].append(r2_score(yte[m], preds[name][m]))
        row = {}
        for name in models:
            arr = np.array(boot[name])
            row[name] = {"r2": float(r2_score(yte, preds[name])),
                         "lo": float(np.percentile(arr, 2.5)),
                         "hi": float(np.percentile(arr, 97.5))}
            log.info("bin %s %-6s R2=%.3f [%.3f, %.3f]", key, name,
                     row[name]["r2"], row[name]["lo"], row[name]["hi"])
        out["models"][key] = row
        for pair in itertools.combinations(models, 2):
            d = np.array(boot[pair[0]]) - np.array(boot[pair[1]])
            out["paired_delta"].setdefault(f"{pair[0]}-{pair[1]}", {})[key] = {
                "mean": float(d.mean()),
                "lo": float(np.percentile(d, 2.5)),
                "hi": float(np.percentile(d, 97.5)),
                "p_pos": float((d > 0).mean())}
            log.info("  Δ %s-%s: %+.4f [%.4f, %.4f] P(>0)=%.2f",
                     pair[0], pair[1], d.mean(),
                     np.percentile(d, 2.5), np.percentile(d, 97.5),
                     (d > 0).mean())

    (TABLES_DIR / "fig_grid_dynfeat_dyn2.json").write_text(
        json.dumps(out, indent=1))
    log.info("saved fig_grid_dynfeat_dyn2.json")


def pd_read_grid():
    import pandas as pd
    meta = pd.read_parquet(PROCESSED_DIR / f"{GRID_STATES}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    return meta


if __name__ == "__main__":
    main()
