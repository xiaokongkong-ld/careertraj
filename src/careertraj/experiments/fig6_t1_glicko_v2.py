"""T1 多位次分类的 Glicko-2 轨迹基线。

用 glicko2.parquet 的赛前评分重建选手生涯 Glicko-2 轨迹，
取前 50 场的 10/20/30/40/50 场端点 + 斜率 + 峰值（与 Elo 轨迹特征同构），
同队列（2005-2016 出道、>=60 场）、3x5 分层 CV、pooled OOF hard AUC。

用法：python -m careertraj.experiments.fig6_t1_glicko_v2
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, RESULTS_DIR
from .fig6_t1 import build_labels
from .fig6_t1_finetune import PlayerWindowDataset
from .fig6_t1_topn import THRESHOLDS

log = logging.getLogger("fig6_t1_glicko_v2")


def build_glicko_traj(lab_index: pd.Index) -> pd.DataFrame:
    g = pd.read_parquet(PROCESSED_DIR / "glicko2.parquet")
    # 选手视角展开：winner 行 + loser 行
    w = g[["date", "winner_id", "w_g2"]].rename(
        columns={"winner_id": "player_id", "w_g2": "g2"})
    l = g[["date", "loser_id", "l_g2"]].rename(
        columns={"loser_id": "player_id", "l_g2": "g2"})
    pl = pd.concat([w, l]).sort_values(["player_id", "date"])
    pl["player_id"] = pl["player_id"].astype(str)
    grp = pl.groupby("player_id")
    rows = {}
    for pid, df in grp:
        if pid not in lab_index:
            continue
        vals = df["g2"].to_numpy(dtype="float64")[:50]
        if len(vals) < 10:
            continue
        feat = {}
        for n in (10, 20, 30, 40, 50):
            if len(vals) >= n:
                feat[f"g2_at{n}"] = vals[n - 1]
        xs = np.arange(1, len(vals) + 1, dtype="float64")
        if len(vals) >= 3:
            feat["g2_slope"] = np.polyfit(xs, vals, 1)[0]
        feat["g2_max50"] = vals.max()
        rows[pid] = feat
    return pd.DataFrame(rows).T


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data = PlayerWindowDataset(60, window_end=50, max_windows=7,
                               windows_name="state_windows_2005_v2.parquet")
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]

    traj = build_glicko_traj(set(players))
    common = [p for p in players if p in traj.index]
    log.info("cohort with glicko: %d / %d", len(common), len(players))
    X = np.nan_to_num(traj.loc[common].to_numpy(dtype="float64"), nan=0.0)

    results = {"n_players": len(common), "thresholds": {}}
    for T in THRESHOLDS:
        y = (lab.loc[common, "best_rank"].to_numpy() <= T).astype(int)
        res_t = {"n_pos": int(y.sum()), "models": {}}
        for mname, mk in {
            "glicko2+et": lambda s: ExtraTreesClassifier(
                n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=s),
            "glicko2+lr": lambda s: make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000)),
        }.items():
            oof = np.zeros(len(common)); cnt = np.zeros(len(common), dtype=int)
            rng = np.random.default_rng(42)
            for r in range(3):
                skf = StratifiedKFold(5, shuffle=True,
                                      random_state=int(rng.integers(0, 2**31 - 1)))
                for tr, te in skf.split(X, y):
                    m = mk(int(rng.integers(0, 2**31 - 1)))
                    m.fit(X[tr], y[tr])
                    oof[te] += m.predict_proba(X[te])[:, 1]; cnt[te] += 1
            auc = float(roc_auc_score(y, oof / cnt))
            res_t["models"][mname] = {"auc": auc}
            np.save(RESULTS_DIR / "tables" /
                    f"fig6_t1_glicko_v2_oof_{mname.replace('+','_')}_top{T}_w50.npy",
                    oof / cnt)
            log.info("== top%-4d %-12s AUC %.4f ==", T, mname, auc)
        results["thresholds"][f"top{T}"] = res_t

    out = RESULTS_DIR / "tables" / "fig6_t1_glicko_v2_w50.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
