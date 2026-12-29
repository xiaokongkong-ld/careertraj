"""recon-only 消融臂的 T3 评估：同一严格隔离配方，仅掩码重建（无动力学/对比）。

协议与 fig_grid_oneckpt 完全一致（le2021 训练、2023+ 测试、Ridge alpha=10、
500 次球员级配对 bootstrap），唯一差别是网格状态来自
pretrain_v18_recononly_hoxp_s42_best（单种子）。
输出 results/tables/fig_grid_recononly.json
"""
from __future__ import annotations

import json
import logging

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, TABLES_DIR
from .fig_grid_history_horizon import BINS, build_samples
from .fig_grid_time6mo_v18main import build_samples_time
from .fig_grid_oneckpt import evaluate, load_states, ridge_preds

log = logging.getLogger("fig_grid_recononly")
TAG = None  # 由 --tag 传入
MODEL_KEY = "model"


def run(samples, y, rng, label, out):
    samples["player_id"] = samples["player_id"].astype(str)
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    players_te = samples["player_id"].to_numpy()[is_te]
    S = load_states(samples, TAG)
    ytr, yte = y[is_tr], y[is_te]
    preds = {MODEL_KEY: ridge_preds(S, is_tr, is_te, ytr)}
    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref",
                      "elos_ref"]].to_numpy()
    et = ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=0,
                             min_samples_leaf=5)
    et.fit(F_hand[is_tr], ytr)
    preds["hand"] = et.predict(F_hand[is_te])
    models, deltas = evaluate(preds, yte, players_te, rng,
                              [(MODEL_KEY, "hand")])
    out[label] = {"models": models, "paired_delta": deltas}
    log.info("[%s] %s=%.3f hand=%.3f", label, MODEL_KEY,
             models[MODEL_KEY]["r2"], models["hand"]["r2"])


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="grid_states_pretrain_v18_recononly_hoxp_s42_last")
    ap.add_argument("--out", default="fig_grid_recononly.json")
    ap.add_argument("--model-key", default="recononly")
    args = ap.parse_args()
    global TAG, MODEL_KEY
    TAG, MODEL_KEY = args.tag, args.model_key
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(0)
    out = {"tag": TAG}

    samples = build_samples()
    for bi, (a, b) in enumerate(BINS):
        run(samples.copy(), samples[f"y{bi}"].to_numpy(), rng,
            f"bin_{a}_{b}", out)

    samples6 = build_samples_time()
    run(samples6, samples6["y"].to_numpy(), rng, "six_month", out)

    (TABLES_DIR / args.out).write_text(json.dumps(out, indent=1))
    log.info("saved %s", args.out)


if __name__ == "__main__":
    main()
