# 三预训练目标（joint / recon-only / AR）× 三种子：T1 Top-5 集成 AUC + 球员级配对 bootstrap
# 三臂队列完全一致（1138 人，OOF 顺序相同），标签只需重建一次。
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

ARMS = {
    "joint": ["v18hoxp", "v18ho_s123", "v18ho_s2024"],
    "recon": ["v18ro_s42", "v18ro_s123", "v18ro_s2024"],
    "ar": ["v18ar_s42", "v18ar_s123", "v18ar_s2024"],
}


def paired_boot(y, s1, s2, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        b = rng.integers(0, n, n)
        if len(np.unique(y[b])) < 2:
            continue
        diffs.append(roc_auc_score(y[b], s1[b]) - roc_auc_score(y[b], s2[b]))
    d = np.array(diffs)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data = PlayerWindowDataset(60, window_end=None, max_windows=7,
                               windows_name="state_windows_2005_v2.parquet")
    lab = build_labels(); lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) & (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    meta = pd_read("pretrain_v18_dual_hoxp_s42_best_2005_v2")
    Xe = np.load(PROCESSED_DIR / "embeddings_pretrain_v18_dual_hoxp_s42_best_2005_v2.npy", mmap_mode="r")
    emb_idx = build_features(meta, np.asarray(Xe), pool="mean").index.astype(str)
    hand = build_handcrafted("state_windows_2005_v2.parquet"); hand.index = hand.index.astype(str)
    keep = set(emb_idx) & set(hand.index)
    common = [p for p in players if p in keep]
    lab = lab.loc[common]
    y = (lab["best_rank"].to_numpy() <= 5).astype(int)
    log.info("cohort %d, pos %d", len(common), int(y.sum()))

    out = {"n_players": len(common), "n_pos": int(y.sum()), "arms": {}}
    data_oof = {}
    for arm, tags in ARMS.items():
        M = []
        for t in tags:
            o = np.load(TABLES / f"fig6_t1_topn_{t}_oof_embed_v9_top5.npy")
            assert len(o) == len(y), f"{t}: {len(o)} vs {len(y)}"
            M.append(o)
        M = np.stack(M)
        data_oof[arm] = M
        per = [roc_auc_score(y, M[i]) for i in range(3)]
        ens = roc_auc_score(y, M.mean(axis=0))
        out["arms"][arm] = {"per_seed": [round(v, 4) for v in per], "ens3": round(ens, 4)}
        log.info("%-6s per-seed %s ens3 %.4f", arm, [round(v, 4) for v in per], ens)

    for other in ["recon", "ar"]:
        m, lo, hi, p = paired_boot(y, data_oof["joint"].mean(axis=0), data_oof[other].mean(axis=0))
        out[f"boot_ens_joint_vs_{other}"] = {"d_mean": round(m, 4), "ci": [round(lo, 4), round(hi, 4)], "P(>0)": round(p, 3)}
        log.info("ens joint vs %-5s d=%.4f [%.4f, %.4f] P(>0)=%.3f", other, m, lo, hi, p)

    per = []
    for i, s in enumerate(["s42", "s123", "s2024"]):
        m, lo, hi, p = paired_boot(y, data_oof["joint"][i], data_oof["recon"][i], n_boot=2000, seed=i)
        per.append({"seed": s, "d_mean": round(m, 4), "ci": [round(lo, 4), round(hi, 4)], "P(>0)": round(p, 3)})
        log.info("per-seed %s joint-recon d=%.4f [%.4f, %.4f] P=%.3f", s, m, lo, hi, p)
    out["boot_per_seed_joint_vs_recon"] = per

    # recon vs ar 参考
    m, lo, hi, p = paired_boot(y, data_oof["recon"].mean(axis=0), data_oof["ar"].mean(axis=0))
    out["boot_ens_recon_vs_ar"] = {"d_mean": round(m, 4), "ci": [round(lo, 4), round(hi, 4)], "P(>0)": round(p, 3)}

    (TABLES / "fig_objective_3seed.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig_objective_3seed.json")


if __name__ == "__main__":
    main()
