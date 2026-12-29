"""TabPFN v2 基线：T3（未来胜率回归），与 fig_grid 系列同协议。

输入 = 手工 5 维（wr20/dom20/oppo20/elo_ref/elos_ref，与 hand 行相同），
模型换成 TabPFNRegressor。训练集超过 10k 时固定种子子采样至 10k
（TabPFN v2 的 in-context 上限）。输出 results/tables/fig_grid_tabpfn.json
"""
from __future__ import annotations

import json
import logging

import numpy as np
from sklearn.metrics import r2_score
from tabpfn import TabPFNRegressor

from ..paths import TABLES_DIR
from .fig_grid_history_horizon import BINS, build_samples
from .fig_grid_time6mo_v18main import build_samples_time

log = logging.getLogger("fig_grid_tabpfn")
MAX_TRAIN = 10000
FEATS = ["wr20", "dom20", "oppo20", "elo_ref", "elos_ref"]


def run(samples, y, label, out):
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    X = samples[FEATS].to_numpy(dtype=np.float64)
    Xtr, Xte = X[is_tr], X[is_te]
    ytr, yte = y[is_tr], y[is_te]
    if len(Xtr) > MAX_TRAIN:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(Xtr), MAX_TRAIN, replace=False)
        Xtr, ytr = Xtr[sel], ytr[sel]
    m = TabPFNRegressor(device="cuda", ignore_pretraining_limits=True)
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    r2 = float(r2_score(yte, p))
    out[label] = {"r2": r2, "n_train": int(len(Xtr)), "n_test": int(len(Xte))}
    log.info("[%s] tabpfn R2=%.3f (train %d test %d)", label, r2,
             len(Xtr), len(Xte))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = {"model": "tabpfn_v2", "features": FEATS}
    samples = build_samples()
    for bi, (a, b) in enumerate(BINS):
        run(samples, samples[f"y{bi}"].to_numpy(), f"bin_{a}_{b}", out)
    samples6 = build_samples_time()
    run(samples6, samples6["y"].to_numpy(), "six_month", out)
    (TABLES_DIR / "fig_grid_tabpfn.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig_grid_tabpfn.json")


if __name__ == "__main__":
    main()
