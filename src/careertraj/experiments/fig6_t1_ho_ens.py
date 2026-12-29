# 全隔离三种子 OOF 集成：同 CV 折下平均三个种子编码器的 OOF 概率，再算 AUC
import json
import logging

import numpy as np
from sklearn.metrics import roc_auc_score

from ..paths import PROCESSED_DIR, RESULTS_DIR
from .fig6_t1 import build_features, build_labels
from .fig6_t1_finetune import PlayerWindowDataset
from .fig6_t1_topn import build_handcrafted, pd_read

log = logging.getLogger(__name__)
TABLES = RESULTS_DIR / "tables"
SEEDS = ["s42", "s123", "s2024"]
RUN = {s: ("pretrain_v17_first_t2021_ho" if s == "s42" else f"pretrain_v17_first_t2021_ho_{s}") for s in SEEDS}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data = PlayerWindowDataset(60, window_end=None, max_windows=7, windows_name="state_windows_2005_v2.parquet")
    lab = build_labels(); lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) & (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    meta = pd_read(f"{RUN['s42']}_best_2005_v2")
    Xe = np.load(PROCESSED_DIR / f"embeddings_{RUN['s42']}_best_2005_v2.npy", mmap_mode="r")
    emb_idx = build_features(meta, np.asarray(Xe), pool="mean").index.astype(str)
    hand = build_handcrafted("state_windows_2005_v2.parquet"); hand.index = hand.index.astype(str)
    keep = set(emb_idx) & set(hand.index)
    common = [p for p in players if p in keep]
    lab = lab.loc[common]
    log.info("cohort %d", len(common))

    out = {}
    for T in [5, 10, 20, 50]:
        y = (lab["best_rank"].to_numpy() <= T).astype(int)
        oofs = []
        aucs = {}
        for s in SEEDS:
            o = np.load(TABLES / f"fig6_t1_topn_ho_{s}_oof_embed_v9_top{T}.npy")
            oofs.append(o)
            aucs[s] = roc_auc_score(y, o)
        ens = np.mean(oofs, axis=0)
        auc_ens = roc_auc_score(y, ens)
        out[f"top{T}"] = {**{k: round(v, 4) for k, v in aucs.items()}, "ens3": round(auc_ens, 4)}
        log.info("top%-3d %s ens=%.4f", T, aucs, auc_ens)
    (TABLES / "fig6_t1_ho_ens.json").write_text(json.dumps(out, indent=1))
    np.save(TABLES / "fig6_t1_ho_ens_oof_top5.npy", np.mean([np.load(TABLES / f"fig6_t1_topn_ho_{s}_oof_embed_v9_top5.npy") for s in SEEDS], axis=0))
    log.info("saved fig6_t1_ho_ens.json")


if __name__ == "__main__":
    main()
