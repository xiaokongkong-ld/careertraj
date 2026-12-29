"""审稿补实验 #8：表征几何的定量指标（替代/补强 t-SNE 定性图）。

在 A 队列（2005-2016 出道，前 50 场窗口均值状态）上：
- kNN 巡回赛纯度（k=5/15/50）：近邻中同巡回赛比例，机会水平 = 多数类占比
- 线性 probe：LogisticRegression 分巡回赛（5 折 CV 准确率/AUC）
- 线性 probe：Top-10 / Top-20 里程碑（5 折 CV AUC，与 ET 读出对照）
输出 results/tables/fig2_knn_purity_v11.json
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from careertraj.paths import PROCESSED_DIR, RESULTS_DIR, PLAYER_MATCHES_PARQUET  # noqa: E402
from careertraj.experiments.fig6_t1 import build_labels  # noqa: E402

log = logging.getLogger(__name__)
EMB = PROCESSED_DIR / "embeddings_pretrain_v11_best_2005_v2.npy"
META = PROCESSED_DIR / "embeddings_pretrain_v11_best_2005_v2_meta.parquet"


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    emb = np.load(EMB)
    meta = pd.read_parquet(META)
    meta["player_id"] = meta["player_id"].astype(str)

    # 球员级状态：前 50 场窗口（end<=50）的均值，L2 归一化
    m50 = meta[meta["end_career_match_no"] <= 50]
    grp = m50.groupby("player_id")
    players = sorted(grp.groups.keys())
    S = np.stack([emb[grp.get_group(p).index.to_numpy()].mean(axis=0) for p in players])
    S = S / np.linalg.norm(S, axis=1, keepdims=True)

    # 巡回赛标签
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=["player_id", "tour"])
    tour_map = pm.assign(player_id=pm["player_id"].astype(str)).groupby("player_id")["tour"].first()
    tour = tour_map.reindex(players).to_numpy()

    # A 队列 + 里程碑标签
    lab = build_labels(); lab.index = lab.index.astype(str)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = set(lab[(lab["n_matches"] >= 60) &
                     (first >= "2005-01-01") & (first <= "2016-12-31")].index)
    keep = np.array([p in cohort for p in players])
    players = [p for p, k in zip(players, keep) if k]
    S, tour = S[keep], tour[keep]
    best_rank = lab.loc[players, "best_rank"].to_numpy()
    log.info("players: %d (ATP %d / WTA %d)", len(players),
             (tour == "ATP").sum(), (tour == "WTA").sum())

    out = {"n_players": len(players)}
    # kNN 纯度
    out["knn_tour_purity"] = {}
    chance = float(max((tour == "ATP").mean(), (tour == "WTA").mean()))
    for k in (5, 15, 50):
        nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(S)
        _, nbr = nn.kneighbors(S)
        purity = float((tour[nbr[:, 1:]] == tour[:, None]).mean())
        out["knn_tour_purity"][str(k)] = {"purity": purity, "chance": chance}
        log.info("kNN purity k=%d: %.4f (chance %.4f)", k, purity, chance)

    # 线性 probe：巡回赛
    clf = LogisticRegression(max_iter=2000, C=1.0)
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    prob = cross_val_predict(clf, S, tour, cv=skf, method="predict_proba")[:, 1]
    pred = (prob > 0.5).astype(int)
    out["linear_probe_tour"] = {
        "auc": float(roc_auc_score((tour == "WTA").astype(int), prob)),
        "acc": float(accuracy_score((tour == "WTA").astype(int), pred)),
    }
    log.info("linear probe tour: AUC %.4f ACC %.4f",
             out["linear_probe_tour"]["auc"], out["linear_probe_tour"]["acc"])

    # 线性 probe：里程碑
    out["linear_probe_milestone"] = {}
    for T in (10, 20, 50):
        y = (best_rank <= T).astype(int)
        prob = cross_val_predict(LogisticRegression(max_iter=2000), S, y,
                                 cv=skf, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, prob))
        out["linear_probe_milestone"][f"top{T}"] = {"auc": auc, "n_pos": int(y.sum())}
        log.info("linear probe top%d: AUC %.4f (pos %d)", T, auc, y.sum())

    path = RESULTS_DIR / "tables" / "fig2_knn_purity_v11.json"
    path.write_text(json.dumps(out, indent=1))
    log.info("saved %s", path)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
