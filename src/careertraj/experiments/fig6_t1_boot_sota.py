"""T1 配对 bootstrap：主模型 vs 每列最强基线（TabDPT / TabICL / 手工 ET）。

复用已存 OOF 预测（同 1,138 人队列、同 3x5 分层 CV 折）：
  embed: fig6_t1_topn_v2_oof_embed_v9_top{T}.npy（v17 主模型，tag=v2 命名）
  hand : fig6_t1_topn_v2_oof_hand_top{T}.npy
  tabfm: fig6_t1_sota_{tabdpt,tabicl}_top{T}.npy
先校验各 OOF 的 AUC 与表 1 数字一致，再做球员级配对 bootstrap（n=500）。
"""
from __future__ import annotations

import json
import logging

import numpy as np
from sklearn.metrics import roc_auc_score

from ..paths import TABLES_DIR
from .fig6_t1 import build_labels
from .fig6_t1_finetune import PlayerWindowDataset
from .fig6_t1_topn import pd_read
from .fig6_t1 import build_features, build_handcrafted
from ..paths import PROCESSED_DIR

log = logging.getLogger("fig6_t1_boot_sota")
THRESHOLDS = [5, 10, 20, 50]
EMB_TAG = "pretrain_v17_first_t2021_best_2005_v2"
WINDOWS = "state_windows_2005_v2.parquet"
N_BOOT = 500


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data = PlayerWindowDataset(60, window_end=None, max_windows=7, windows_name=WINDOWS)
    lab = build_labels(); lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    meta = pd_read(EMB_TAG)
    Xe = np.load(PROCESSED_DIR / f"embeddings_{EMB_TAG}.npy", mmap_mode="r")
    emb_idx = build_features(meta, np.asarray(Xe), pool="mean").index.astype(str)
    hand = build_handcrafted(WINDOWS); hand.index = hand.index.astype(str)
    keep = set(emb_idx) & set(hand.index)
    common = [p for p in players if p in keep]
    log.info("cohort: %d", len(common))
    lab = lab.loc[common]

    rng = np.random.default_rng(0)
    out = {"n_players": len(common), "n_boot": N_BOOT, "thresholds": {}}
    for T in THRESHOLDS:
        y = (lab["best_rank"].to_numpy() <= T).astype(int)
        preds = {
            "embed": np.load(TABLES_DIR / f"fig6_t1_topn_v2_oof_embed_v9_top{T}.npy"),
            "hand": np.load(TABLES_DIR / f"fig6_t1_topn_v2_oof_hand_top{T}.npy"),
            "tabdpt": np.load(TABLES_DIR / f"fig6_t1_sota_tabdpt_top{T}.npy"),
            "tabicl": np.load(TABLES_DIR / f"fig6_t1_sota_tabicl_top{T}.npy"),
        }
        aucs = {k: roc_auc_score(y, p) for k, p in preds.items()}
        log.info("top%-3d AUC check: %s", T, {k: round(v, 4) for k, v in aucs.items()})

        deltas = {k: [] for k in ("hand", "tabdpt", "tabicl")}
        n = len(y)
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            ya = y[idx]
            if ya.sum() in (0, n):
                continue
            ae = roc_auc_score(ya, preds["embed"][idx])
            for k in deltas:
                deltas[k].append(ae - roc_auc_score(ya, preds[k][idx]))
        res = {"auc": {k: round(v, 4) for k, v in aucs.items()}, "delta_vs_embed": {}}
        for k, dl in deltas.items():
            dl = np.array(dl)
            res["delta_vs_embed"][k] = {
                "mean": float(dl.mean()),
                "lo": float(np.quantile(dl, 0.025)),
                "hi": float(np.quantile(dl, 0.975)),
                "p_pos": float((dl > 0).mean()),
            }
        out["thresholds"][f"top{T}"] = res
        log.info("top%-3d deltas: %s", T,
                 {k: (round(v["mean"], 4), round(v["p_pos"], 3))
                  for k, v in res["delta_vs_embed"].items()})

    (TABLES_DIR / "fig6_t1_boot_sota.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig6_t1_boot_sota.json")


if __name__ == "__main__":
    main()
