"""线性探针 + 子空间探针（审稿回应用）。

A. T1 线性探针：冻结 v16 嵌入 + LogisticRegression，与 ExtraTrees 读出对比
   （证明表征中的精英信号是线性可分的，不是树读出器挖出来的）。
B. 子空间解耦探针：
   - 静态子空间 s[:384] 应在身份属性任务上强（巡回赛 ATP/WTA 分类）；
   - 动态子空间 s[384:] 应在状态任务上强（未来胜率网格回归）；
   - 交叉验证：静态做状态任务、动态做身份任务都应明显更差。
输出 results/tables/fig_linear_probe_v17.json
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from careertraj.paths import PROCESSED_DIR, TABLES_DIR  # noqa: E402
from careertraj.experiments.fig6_t1 import (  # noqa: E402
    build_features, build_labels)
from careertraj.experiments.fig6_t1_topn import pd_read  # noqa: E402
from careertraj.experiments.fig6_t1_finetune import (  # noqa: E402
    PlayerWindowDataset)
from careertraj.experiments.fig_grid_history_horizon import (  # noqa: E402
    BINS, build_samples)
from careertraj.experiments.fig_grid_ablation import load_states  # noqa: E402

log = logging.getLogger("fig_linear_probe")
EMB_TAG = "pretrain_v17_first_t2021_best_2005_v2"
GRID_TAG = "pretrain_v16_dyn_t2021_best"
DYN = 128


def lr_oof_auc(X, y, repeats=3):
    oof = np.zeros(len(y)); cnt = np.zeros(len(y), dtype=int)
    rng = np.random.default_rng(42)
    for r in range(repeats):
        skf = StratifiedKFold(5, shuffle=True,
                              random_state=int(rng.integers(0, 2**31 - 1)))
        for tr, te in skf.split(X, y):
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=3000))
            m.fit(X[tr], y[tr])
            oof[te] += m.predict_proba(X[te])[:, 1]; cnt[te] += 1
    return float(roc_auc_score(y, oof / cnt))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = {}

    # ---------- A. T1 线性探针 ----------
    data = PlayerWindowDataset(60, window_end=None, max_windows=7,
                               windows_name="state_windows_2005_v2.parquet")
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]
    X = np.load(PROCESSED_DIR / f"embeddings_{EMB_TAG}.npy", mmap_mode="r")
    meta = pd_read(EMB_TAG)
    emb = build_features(meta, np.asarray(X), pool="mean")
    emb.index = emb.index.astype(str)
    common = [p for p in players if p in emb.index]
    Xe = np.nan_to_num(emb.loc[common].to_numpy(dtype="float64"), nan=0.0)
    log.info("T1 linear probe cohort %d", len(common))
    out["t1_linear_probe"] = {"n": len(common), "emb_tag": EMB_TAG, "auc": {}}
    for T in (5, 10, 20, 50):
        y = (lab.loc[common, "best_rank"].to_numpy() <= T).astype(int)
        auc = lr_oof_auc(Xe, y)
        out["t1_linear_probe"]["auc"][f"top{T}"] = auc
        log.info("T1 linear top%-3d AUC %.4f (pos %d)", T, auc, int(y.sum()))

    # ---------- B1. 子空间 × 巡回赛分类（身份属性） ----------
    tour_map = (pd.read_parquet(PROCESSED_DIR / "state_windows_2005_v2.parquet",
                                columns=["player_id", "tour"])
                .drop_duplicates("player_id").set_index("player_id")["tour"])
    tour_map.index = tour_map.index.astype(str)
    sub_players = [p for p in common if p in tour_map.index]
    y_tour = (tour_map.loc[sub_players].to_numpy() == "WTA").astype(int)
    Xt = np.nan_to_num(emb.loc[sub_players].to_numpy(dtype="float64"), nan=0.0)
    out["subspace_tour"] = {
        "n": len(sub_players),
        "static_auc": lr_oof_auc(Xt[:, :-DYN], y_tour),
        "dyn_auc": lr_oof_auc(Xt[:, -DYN:], y_tour),
        "full_auc": lr_oof_auc(Xt, y_tour)}
    log.info("tour probe: static %.4f dyn %.4f full %.4f",
             out["subspace_tour"]["static_auc"], out["subspace_tour"]["dyn_auc"],
             out["subspace_tour"]["full_auc"])

    # ---------- B2. 子空间 × 未来胜率（状态属性） ----------
    samples = build_samples()
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy(); is_te = (year >= 2023).to_numpy()
    S = load_states(samples, f"grid_states_{GRID_TAG}")
    out["subspace_grid"] = {}
    for bi, (a, b) in enumerate(BINS):
        key = f"{a}-{b}"
        y = samples[f"y{bi}"].to_numpy()
        row = {}
        for name, Xs in [("static", S[:, :-DYN]), ("dyn", S[:, -DYN:]),
                         ("full", S)]:
            m = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            m.fit(Xs[is_tr], y[is_tr])
            row[name] = float(r2_score(y[is_te], m.predict(Xs[is_te])))
        out["subspace_grid"][key] = row
        log.info("grid %s: static %.4f dyn %.4f full %.4f", key,
                 row["static"], row["dyn"], row["full"])

    (TABLES_DIR / "fig_linear_probe_v17.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig_linear_probe_v17.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
