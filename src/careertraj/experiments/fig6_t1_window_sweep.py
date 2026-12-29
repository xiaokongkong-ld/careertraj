"""T1 窗口长度侦察：用生涯前 50/100/150/200 场预测 Top-20/Top-10。

快速版：冻结 v2 嵌入（mean pooling over 窗口）+ LR，手工签名 + ExtraTrees，
1×5 选手级分层 CV。看出趋势后再决定是否上微调大跑。

用法：
  python -m careertraj.experiments.fig6_t1_window_sweep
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

from ..paths import PROCESSED_DIR, STATE_WINDOWS_PARQUET, TABLES_DIR
from ..state_windows import feature_columns
from .fig6_t1 import build_labels

log = logging.getLogger("fig6_t1_window_sweep")
WINDOWS_ENDS = [50, 100, 150, 200]


def cv_auc(X, y, clf_fn, rng) -> float:
    skf = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(0, 2**31 - 1)))
    oof = np.zeros(len(y))
    for tr, te in skf.split(np.zeros(len(y)), y):
        clf = clf_fn()
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(2026)

    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")]

    meta = pd.read_parquet(PROCESSED_DIR / "embeddings_pretrain_v2_best_2005_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    X_emb = np.load(PROCESSED_DIR / "embeddings_pretrain_v2_best_2005.npy",
                    mmap_mode="r")
    win = pd.read_parquet(STATE_WINDOWS_PARQUET.with_name("state_windows_2005.parquet"))
    win["player_id"] = win["player_id"].astype(str)
    feats = feature_columns(win)

    def lr():
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, C=1.0))

    def et():
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5,
                                    n_jobs=-1, random_state=42)

    out = {}
    for W in WINDOWS_ENDS:
        # 嵌入：end<=W 的窗口 mean pooling
        m = meta[meta["end_career_match_no"] <= W]
        emb = pd.DataFrame(np.asarray(X_emb[m.index]), index=m["player_id"].values)
        emb = emb.groupby(level=0).mean()
        # 手工：end<=W 的窗口 82 维均值
        h = win[win["end_career_match_no"] <= W]
        hand = h.groupby("player_id")[feats].mean()
        common = [p for p in cohort.index if p in emb.index and p in hand.index]
        y20 = cohort.loc[common, "top20"].to_numpy()
        y10 = cohort.loc[common, "top10"].to_numpy()
        E = emb.loc[common].to_numpy()
        H = hand.loc[common].to_numpy()
        row = {"n_players": len(common)}
        for tname, y in [("top20", y20), ("top10", y10)]:
            row[tname] = {
                "embed_lr": cv_auc(E, y, lr, rng),
                "hand_et": cv_auc(H, y, et, rng),
            }
        out[f"first{W}"] = row
        log.info("W=%d n=%d | top20 emb %.4f hand %.4f | top10 emb %.4f hand %.4f",
                 W, len(common), row["top20"]["embed_lr"], row["top20"]["hand_et"],
                 row["top10"]["embed_lr"], row["top10"]["hand_et"])

    (TABLES_DIR / "fig6_t1_window_sweep.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
