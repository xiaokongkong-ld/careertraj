"""汇总 fig6_t1_finetune：与冻结嵌入/手工基线的配对 bootstrap + encompassing + 探针集成。

输入：
  results/tables/fig6_t1_finetune.json
  results/tables/fig6_t1_ft_{target}_{mode}_aug{aug}.npy
  results/tables/fig6_t1_cv_oof.npz   （冻结嵌入 logistic 的 OOF：hand/elo/embed）

输出：results/tables/fig6_t1_finetune_compare.json
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from ..paths import TABLES_DIR
from .fig6_t1 import encompassing_test, paired_bootstrap_auc_diff


def main() -> None:
    rng = np.random.default_rng(777)
    oof = np.load(TABLES_DIR / "fig6_t1_cv_oof.npz", allow_pickle=True)
    ft = json.loads((TABLES_DIR / "fig6_t1_finetune.json").read_text())
    out = {"n_players": int(ft["n_players"]), "targets": {}}

    for target in ("top20", "top10"):
        y = oof[f"y_{target}"]
        p_hand = oof[f"p_{target}_hand"]
        p_elo = oof[f"p_{target}_elo"]
        p_emb = oof[f"p_{target}_embed"]
        out["targets"][target] = {
            "frozen_logistic": {
                "hand": float(roc_auc_score(y, p_hand)),
                "elo": float(roc_auc_score(y, p_elo)),
                "embed": float(roc_auc_score(y, p_emb)),
            }
        }
        for key in ft["targets"][target]:
            p = np.load(TABLES_DIR / f"fig6_t1_ft_{target}_{key}.npy")
            row = {
                "auc": float(roc_auc_score(y, p)),
                "minus_hand": paired_bootstrap_auc_diff(y, p, p_hand, rng, 2000),
                "minus_frozen_embed": paired_bootstrap_auc_diff(y, p, p_emb, rng, 2000),
                "encompassing_vs_elo": encompassing_test(y, p_elo, p, rng, 1000),
            }
            # 与冻结嵌入 logistic 的概率集成（OOF 内选择权重仅作诊断，不作验收口径）
            ens = {}
            for w in (0.0, 0.25, 0.5, 0.75, 1.0):
                pe = w * p + (1 - w) * p_emb
                ens[str(w)] = float(roc_auc_score(y, pe))
            row["ensemble_with_frozen_embed_auc"] = ens
            out["targets"][target][key] = row

    (TABLES_DIR / "fig6_t1_finetune_compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["targets"], indent=1))


if __name__ == "__main__":
    main()
