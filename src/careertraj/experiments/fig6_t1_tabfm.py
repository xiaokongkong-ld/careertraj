"""T1 表格基座模型基线：TabDPT / TabICL（与最终表 1 完全同队列同协议）。

- 队列：2005-2016 出道、n_matches>=60，且同时在 v17 嵌入索引与手工特征索引中（n=1,138）。
- 特征：与手工 ET 相同的 82 通道手工特征（同特征、不同模型）。
- 协议：分层 5 折 × 3 重复，pooled OOF hard AUC。
输出：results/tables/fig6_t1_tabfm.json + fig6_t1_sota_{model}_top{T}.npy（OOF）
"""
from __future__ import annotations

import json
import logging

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..paths import PROCESSED_DIR, TABLES_DIR
from .fig6_t1 import build_features, build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset
from .fig6_t1_topn import pd_read

log = logging.getLogger("fig6_t1_tabfm")
THRESHOLDS = [5, 10, 20, 50]
WINDOWS = "state_windows_2005_v2.parquet"
EMB_TAG = "pretrain_v18_dual_hoxp_s42_best_2005_v2"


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

    meta = pd_read(EMB_TAG)
    Xe = np.load(PROCESSED_DIR / f"embeddings_{EMB_TAG}.npy", mmap_mode="r")
    emb_idx = build_features(meta, np.asarray(Xe), pool="mean", window_end=50).index.astype(str)
    hand = build_handcrafted(WINDOWS, window_end=50)
    hand.index = hand.index.astype(str)
    keep = set(emb_idx) & set(hand.index)
    common = [p for p in players if p in keep]
    log.info("cohort: %d", len(common))

    X = np.nan_to_num(hand.loc[common].to_numpy(dtype="float64"), nan=0.0)
    lab = lab.loc[common]

    from tabdpt import TabDPTClassifier
    from tabicl import TabICLClassifier
    makers = {
        "tabdpt": lambda: TabDPTClassifier(compile=False, use_flash=False),
        "tabicl": lambda: TabICLClassifier(),
    }

    results = {"n_players": len(common), "thresholds": {}}
    for T in THRESHOLDS:
        y = (lab["best_rank"].to_numpy() <= T).astype(int)
        res_t = {"n_pos": int(y.sum()), "models": {}}
        for name, mk in makers.items():
            oof = np.zeros(len(common)); cnt = np.zeros(len(common), dtype=int)
            rng = np.random.default_rng(42)
            t0 = __import__("time").time()
            for r in range(3):
                skf = StratifiedKFold(5, shuffle=True,
                                      random_state=int(rng.integers(0, 2**31 - 1)))
                for tr, te in skf.split(X, y):
                    m = mk()
                    m.fit(X[tr], y[tr])
                    oof[te] += m.predict_proba(X[te])[:, 1]; cnt[te] += 1
            p = oof / cnt
            auc = float(roc_auc_score(y, p))
            res_t["models"][name] = {"auc": auc}
            np.save(TABLES_DIR / f"fig6_t1_sota_{name}_top{T}_w50.npy", p)
            log.info("== top%-4d %-8s AUC %.4f (%.0fs) ==", T, name, auc,
                     __import__("time").time() - t0)
        results["thresholds"][f"top{T}"] = res_t

    out = TABLES_DIR / "fig6_t1_tabfm_w50.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
