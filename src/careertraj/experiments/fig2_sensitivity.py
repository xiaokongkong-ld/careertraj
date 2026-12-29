"""Fig 2 补充：Leiden 分辨率敏感性扫描（回复审稿人"结论是否依赖聚类粒度"）。

对 resolution ∈ {0.25, 0.5, 1.0, 2.0, 4.0} 重跑：train 聚类 -> test 质心归入 ->
报 K、test MI、Cramér's V。出表 + 折线图。

用法：python -m careertraj.experiments.fig2_sensitivity
"""
from __future__ import annotations

import json
import logging

import igraph as ig
import leidenalg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..paths import FIGURES_DIR, TABLES_DIR
from .common import load_embedding_frame
from .fig2 import assign_to_centroids, independence_stats, knn_graph

log = logging.getLogger("fig2s")

RESOLUTIONS = [0.25, 0.5, 1.0, 2.0, 4.0]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    X, meta = load_embedding_frame()
    is_train = (meta["split"] == "train").to_numpy()
    is_test = (meta["split"] == "test").to_numpy()
    ranked = (meta["rank_band"] != "Unranked").to_numpy()
    bands_test = meta.loc[is_test & ranked, "rank_band"]

    log.info("building kNN graph on train ...")
    g = knn_graph(X[is_train])
    Xtr = X[is_train]

    rows = []
    for res in RESOLUTIONS:
        part = leidenalg.find_partition(
            g, leidenalg.RBConfigurationVertexPartition, weights="weight",
            resolution_parameter=res, seed=42,
        )
        labels = np.array(part.membership)
        K = len(np.unique(labels))
        test_labels = assign_to_centroids(X[is_test], Xtr, labels)
        st = independence_stats(test_labels[ranked[is_test]], bands_test)
        rows.append({"resolution": res, "K": K, "test_mi": st["normalized_mi"],
                     "cramers_v": st["cramers_v"]})
        log.info("res=%.2f -> K=%d, MI=%.4f, V=%.3f", res, K,
                 st["normalized_mi"], st["cramers_v"])

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "fig2_resolution_sensitivity.json").write_text(json.dumps(rows, indent=1))

    fig, ax1 = plt.subplots(figsize=(6.5, 4.2))
    ax1.plot([r["K"] for r in rows], [r["test_mi"] for r in rows], "o-", color="#1f77b4")
    ax1.axhline(0.15, ls="--", color="grey", lw=1, label="pre-registered threshold 0.15")
    for r in rows:
        ax1.annotate(f"res={r['resolution']}", (r["K"], r["test_mi"]),
                     textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax1.set_xlabel("Number of Leiden clusters K")
    ax1.set_ylabel("Test-set normalized MI (cluster × rank band)")
    ax1.set_title("Ranking–style association is robust to clustering granularity")
    ax1.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out = FIGURES_DIR / "fig2_resolution_sensitivity.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("figure -> %s", out)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
