"""T1 SOTA 基线：CatBoost / TabPFN / 场地Elo 轨迹（与 fig6_t1_topn 同队列同协议）。

- 队列与标签顺序：与 fig6_t1_boot 完全相同（PlayerWindowDataset 过滤后的 2005-2016 队列）。
- 特征：CatBoost/TabPFN 用与手工 ET 相同的 82 通道手工特征（同特征、不同模型）；
  surf_elo 基线用场地 Elo 轨迹（10/20/30/40/50 场取值 + 斜率）+ 逻辑回归。
- 协议：分层 5 折 × 3 重复，pooled OOF hard AUC。
输出：results/tables/fig6_t1_sota.json + fig6_t1_sota_{model}_top{T}.npy（OOF）
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, TABLES_DIR
from .fig6_t1 import build_features, build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset

log = logging.getLogger("fig6_t1_sota")
THRESHOLDS = [5, 10, 20, 50]
WINDOWS = "state_windows_2005_v2.parquet"


def surf_elo_features(players: list[str]) -> np.ndarray:
    pm = pd.read_parquet(PROCESSED_DIR / "player_matches_v2.parquet",
                         columns=["player_id", "career_match_no", "elo_surf"])
    pm["player_id"] = pm["player_id"].astype(str)
    ks = [10, 20, 30, 40, 50]
    piv = (pm[pm["career_match_no"].isin(ks)]
           .pivot_table(index="player_id", columns="career_match_no",
                        values="elo_surf", aggfunc="last"))
    piv = piv.reindex(players)
    X = piv[[k for k in ks]].to_numpy(dtype=np.float64)
    slope = (X[:, -1] - X[:, 0]) / 40.0
    X = np.hstack([X, slope[:, None]])
    # 缺失（生涯不足 50 场的边缘情形已按 n_matches>=60 过滤，基本无缺失）以列中位数填充
    for j in range(X.shape[1]):
        col = X[:, j]
        col[np.isnan(col)] = np.nanmedian(col)
    return X


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data = PlayerWindowDataset(60, window_end=50, max_windows=7,
                               windows_name=WINDOWS)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    hand = build_handcrafted(WINDOWS, window_end=50)
    hand.index = hand.index.astype(str)
    # 与表 1 主队列一致：再交 v18-s42 嵌入池化索引
    from .fig6_t1_topn import pd_read as _pd_read
    meta = _pd_read("pretrain_v18_dual_hoxp_s42_best_2005_v2")
    Xe = np.load(PROCESSED_DIR /
                 "embeddings_pretrain_v18_dual_hoxp_s42_best_2005_v2.npy",
                 mmap_mode="r")
    emb_idx = build_features(meta, np.asarray(Xe), pool="mean",
                             window_end=50).index.astype(str)
    players = [p for p in players
               if p in set(emb_idx) & set(hand.index)]
    lab = lab.loc[players]
    n = len(players)
    log.info("players: %d", n)

    X_hand = hand.loc[players].to_numpy(dtype=np.float64)
    X_surf = surf_elo_features(players)

    from catboost import CatBoostClassifier
    from tabpfn import TabPFNClassifier

    def make_models():
        return {
            "catboost": lambda: CatBoostClassifier(
                iterations=600, depth=6, learning_rate=0.05,
                verbose=0, allow_writing_files=False, random_seed=0),
            "tabpfn": lambda: TabPFNClassifier(device="cpu"),
        }

    rng = np.random.default_rng(42)
    out = {"n_players": n, "thresholds": {}}
    for T in THRESHOLDS:
        y = (lab["best_rank"].to_numpy() <= T).astype(int)
        res = {}
        for name, ctor in make_models().items():
            t0 = time.time()
            try:
                oof = np.zeros(n)
                for r in range(3):
                    skf = StratifiedKFold(5, shuffle=True,
                                          random_state=int(rng.integers(0, 2**31 - 1)))
                    for tr, te in skf.split(np.zeros(n), y):
                        clf = ctor()
                        clf.fit(X_hand[tr], y[tr])
                        oof[te] += clf.predict_proba(X_hand[te])[:, 1] / 3.0
                auc = roc_auc_score(y, oof)
                res[name] = auc
                np.save(TABLES_DIR / f"fig6_t1_sota_{name}_top{T}_w50.npy", oof)
                log.info("top%d %-9s AUC=%.4f (%ds)", T, name, auc, time.time() - t0)
            except Exception as e:
                log.warning("top%d %s FAILED: %s", T, name, e)
                res[name] = None
        # 场地 Elo 逻辑回归
        oof = np.zeros(n)
        for r in range(3):
            skf = StratifiedKFold(5, shuffle=True,
                                  random_state=int(rng.integers(0, 2**31 - 1)))
            for tr, te in skf.split(np.zeros(n), y):
                clf = make_pipeline(StandardScaler(),
                                    LogisticRegression(max_iter=2000, C=1.0))
                clf.fit(X_surf[tr], y[tr])
                oof[te] += clf.predict_proba(X_surf[te])[:, 1] / 3.0
        auc = roc_auc_score(y, oof)
        res["surf_elo"] = auc
        np.save(TABLES_DIR / f"fig6_t1_sota_surf_elo_top{T}_w50.npy", oof)
        log.info("top%d %-9s AUC=%.4f", T, "surf_elo", auc)
        out["thresholds"][f"top{T}"] = res

    with open(TABLES_DIR / "fig6_t1_sota_w50.json", "w") as f:
        json.dump(out, f, indent=2)
    log.info("saved fig6_t1_sota.json")


if __name__ == "__main__":
    main()
