"""TabPFN v2 基线：T1（里程碑分类），与 fig6_t1_topn 完全同协议。

输入 = 手工 82 维 signature 均值（与 hand 行相同），模型换成 TabPFN v2
（in-context 学习，无训练），3x5 选手级分层 CV、pooled OOF AUC。
输出 results/tables/fig6_t1_tabpfn.json
"""
from __future__ import annotations

import json
import logging

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier

from ..paths import RESULTS_DIR
from .fig6_t1 import build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset

log = logging.getLogger("fig6_t1_tabpfn")
THRESHOLDS = (5, 10, 20, 50, 100)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data = PlayerWindowDataset(60, window_end=None, max_windows=7,
                               windows_name="state_windows_2005_v2.parquet")
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]

    hand = build_handcrafted("state_windows_2005_v2.parquet")
    hand.index = hand.index.astype(str)
    common = [p for p in players if p in hand.index]
    X = np.nan_to_num(hand.loc[common].to_numpy(dtype="float64"), nan=0.0)
    log.info("cohort: %d, features: %s", len(common), X.shape)

    results = {"n_players": len(common), "model": "tabpfn_v2",
               "features": "handcrafted_82d", "thresholds": {}}
    for T in THRESHOLDS:
        y = (lab.loc[common, "best_rank"].to_numpy() <= T).astype(int)
        pos = int(y.sum())
        oof = np.zeros(len(common)); cnt = np.zeros(len(common), dtype=int)
        rng = np.random.default_rng(42)
        for r in range(3):
            skf = StratifiedKFold(5, shuffle=True,
                                  random_state=int(rng.integers(0, 2**31 - 1)))
            for tr, te in skf.split(X, y):
                m = TabPFNClassifier(device="cuda", ignore_pretraining_limits=True)
                m.fit(X[tr], y[tr])
                oof[te] += m.predict_proba(X[te])[:, 1]; cnt[te] += 1
        p = oof / cnt
        auc = float(roc_auc_score(y, p))
        results["thresholds"][f"top{T}"] = {"n_pos": pos, "auc": auc}
        log.info("== top%-4d tabpfn AUC %.4f (pos %d) ==", T, auc, pos)
        np.save(RESULTS_DIR / "tables" / f"fig6_t1_tabpfn_oof_top{T}.npy", p)
    (RESULTS_DIR / "tables" / "fig6_t1_tabpfn.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved fig6_t1_tabpfn.json")


if __name__ == "__main__":
    main()
