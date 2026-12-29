"""Fig 2｜核心结果：排名不能完全解释选手状态（对标 zonation ≠ 细胞类别）。

流程：
1. Leiden 在 **train** 窗口嵌入上聚类（kNN 图, cosine, k=15）；
2. val/test 窗口按最近簇质心（cosine）归入，避免在评估集上重新聚类；
3. 独立性统计（默认报 test split）：簇 × 排名带的卡方检验 + 归一化互信息；
4. 簇稳定性：train 上 20 次 80% bootstrap 重聚类，每簇最大 Jaccard；
5. "intermixed" 可视化：各排名带内簇构成的堆叠条形图（对标亚区交错 mosaic）。

门槛（规格书 §4 Fig2 / §6）：MI < 0.15 且 bootstrap Jaccard ≥ 0.75。

用法：python -m careertraj.experiments.fig2 [--n-boot 20]
"""
from __future__ import annotations

import argparse
import json
import logging

import igraph as ig
import leidenalg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency
from sklearn.metrics import normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

from ..paths import FIGURES_DIR, TABLES_DIR
from .common import load_embedding_frame

log = logging.getLogger("fig2")

BAND_ORDER = ["Top 10", "11-50", "51-100", "100+"]


def knn_graph(X: np.ndarray, k: int = 15) -> ig.Graph:
    """cosine kNN 图 -> igraph（边权 = 相似度）。"""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-9)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(Xn)
    dist, idx = nn.kneighbors(Xn)
    n = len(Xn)
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].ravel()
    w = (1.0 - dist[:, 1:]).ravel()
    g = ig.Graph(n=n, edges=list(zip(rows.tolist(), cols.tolist())), directed=False)
    g.es["weight"] = w.tolist()
    return g.simplify(combine_edges={"weight": "max"})  # 保留权重属性


def leiden_labels(X: np.ndarray, seed: int = 42) -> np.ndarray:
    g = knn_graph(X)
    part = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition, weights="weight",
        resolution_parameter=1.0, seed=seed,
    )
    return np.array(part.membership)


def assign_to_centroids(X: np.ndarray, ref: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """把 X 中的点归到 ref 各簇的最近质心（cosine）。"""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-9)
    cents = []
    for c in np.unique(labels):
        v = ref[labels == c].mean(axis=0)
        cents.append(v / np.linalg.norm(v).clip(min=1e-9))
    C = np.stack(cents)
    return np.unique(labels)[(Xn @ C.T).argmax(axis=1)]


def independence_stats(labels: np.ndarray, bands: pd.Series) -> dict:
    tab = pd.crosstab(labels, bands)
    tab = tab.reindex(columns=[b for b in BAND_ORDER if b in tab.columns], fill_value=0)
    chi2, p, dof, _ = chi2_contingency(tab)
    n = tab.values.sum()
    cramers_v = float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))
    mi = float(normalized_mutual_info_score(labels, bands, average_method="arithmetic"))
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof),
            "cramers_v": cramers_v, "normalized_mi": mi, "n": int(n),
            "table": tab.to_dict()}


def bootstrap_stability(X: np.ndarray, ref_labels: np.ndarray, n_boot: int = 20,
                        frac: float = 0.8, seed: int = 42) -> dict:
    """每次抽 80% 重聚类；对参考簇找最大 Jaccard 匹配，报每簇均值。"""
    rng = np.random.default_rng(seed)
    K = len(np.unique(ref_labels))
    jac = np.zeros((K, n_boot))
    ref_sets = [set(np.where(ref_labels == c)[0].tolist()) for c in np.unique(ref_labels)]
    for b in range(n_boot):
        idx = np.sort(rng.choice(len(X), size=int(len(X) * frac), replace=False))
        boot = leiden_labels(X[idx], seed=seed + 1 + b)
        boot_sets = [set(idx[np.where(boot == c)[0]].tolist()) for c in np.unique(boot)]
        # Hungarian 匹配（最大化总 Jaccard）
        J = np.zeros((len(ref_sets), len(boot_sets)))
        for i, rs in enumerate(ref_sets):
            for j, bs in enumerate(boot_sets):
                inter = len(rs & bs)
                J[i, j] = inter / max(1, len(rs | bs))
        ri, ci = linear_sum_assignment(-J)
        for i, j in zip(ri, ci):
            jac[i, b] = J[i, j]
        log.info("boot %d/%d done", b + 1, n_boot)
    per_cluster = jac.mean(axis=1)
    return {"per_cluster_jaccard": per_cluster.tolist(),
            "mean_jaccard": float(per_cluster.mean()),
            "min_jaccard": float(per_cluster.min())}


def residualize_on_rank(X: np.ndarray, meta: pd.DataFrame, is_train: np.ndarray) -> np.ndarray:
    """排名残差化：train 上学 embedding ~ log1p(rank) 岭回归，全体取残差。

    直接检验规格书 §10 预案：排名解释不掉的子空间里风格结构是否依然稳定。
    """
    from sklearn.linear_model import Ridge

    y = np.log1p(meta["end_rank"].to_numpy(dtype="float64"))
    ok = ~np.isnan(y)
    fit = is_train & ok
    reg = Ridge(alpha=1.0).fit(y[fit].reshape(-1, 1), X[fit])
    Xr = X.copy()
    Xr[ok] = X[ok] - reg.predict(y[ok].reshape(-1, 1))
    return Xr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=20)
    parser.add_argument("--residualize", action="store_true",
                        help="对嵌入做排名残差化后再聚类（规格书 §10 预案）")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    X, meta = load_embedding_frame()
    is_train = (meta["split"] == "train").to_numpy()
    is_test = (meta["split"] == "test").to_numpy()
    ranked = (meta["rank_band"] != "Unranked").to_numpy()
    if args.residualize:
        log.info("residualizing embeddings on log1p(rank) (fit on train) ...")
        X = residualize_on_rank(X, meta, is_train)

    log.info("Leiden clustering on train windows (%d) ...", is_train.sum())
    train_labels = leiden_labels(X[is_train])
    K = len(np.unique(train_labels))
    sizes = np.bincount(train_labels)
    log.info("clusters: K=%d, sizes=%s", K, sizes.tolist())

    meta["cluster"] = -1
    meta.loc[is_train, "cluster"] = train_labels
    log.info("assigning val/test to nearest centroids ...")
    rest = ~is_train
    meta.loc[rest, "cluster"] = assign_to_centroids(
        X[rest], X[is_train], train_labels
    )

    # 独立性统计：主报 test split（防泄漏口径），附 train 参考
    stats = {
        "n_clusters": int(K),
        "cluster_sizes_train": sizes.tolist(),
        "test": independence_stats(
            meta.loc[is_test & ranked, "cluster"].to_numpy(),
            meta.loc[is_test & ranked, "rank_band"],
        ),
        "train_reference": independence_stats(
            meta.loc[is_train & ranked, "cluster"].to_numpy(),
            meta.loc[is_train & ranked, "rank_band"],
        ),
    }
    log.info("test MI=%.4f (threshold < 0.15), Cramér's V=%.4f, chi2 p=%.3g",
             stats["test"]["normalized_mi"], stats["test"]["cramers_v"],
             stats["test"]["p_value"])

    log.info("bootstrap stability (n=%d) ...", args.n_boot)
    # 簇归属落盘，供 Fig 3/5、CareerBench 复用（含质心归入的 val/test）
    from ..paths import PROCESSED_DIR

    meta[["window_id", "player_id", "split", "cluster"]].to_parquet(
        PROCESSED_DIR / "style_clusters.parquet", index=False
    )
    if args.n_boot > 0:
        stab = bootstrap_stability(X[is_train], train_labels, n_boot=args.n_boot)
    else:
        stab = {"per_cluster_jaccard": [], "mean_jaccard": float("nan"),
                "min_jaccard": float("nan")}
    stats["stability"] = stab
    log.info("bootstrap Jaccard: mean=%.3f min=%.3f (threshold >= 0.75)",
             stab["mean_jaccard"], stab["min_jaccard"])

    # intermixed 可视化：各排名带内簇构成堆叠条形
    sub = meta[ranked]
    tab = pd.crosstab(sub["rank_band"], sub["cluster"])
    tab = tab.reindex(index=BAND_ORDER, fill_value=0)
    prop = tab.div(tab.sum(axis=1), axis=0)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    bottom = np.zeros(len(tab))
    cmap = plt.get_cmap("tab20")
    for j, c in enumerate(tab.columns):
        ax.bar(tab.index, prop[c], bottom=bottom, color=cmap(j % 20),
               label=f"C{c} (n={sizes[c] if c < len(sizes) else 0})", width=0.65)
        bottom += prop[c].to_numpy()
    ax.set_ylabel("Proportion of style cluster within rank band")
    ax.set_xlabel("Ranking band")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=2, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_title(
        f"Style clusters intermix within ranking bands\n"
        f"test-set normalized MI = {stats['test']['normalized_mi']:.3f} "
        f"(Cramér's V = {stats['test']['cramers_v']:.3f}), "
        f"bootstrap Jaccard = {stab['mean_jaccard']:.2f}",
        fontsize=11,
    )
    fig.tight_layout()
    suffix = "_resid" if args.residualize else ""
    out_fig = FIGURES_DIR / f"fig2_intermixed_mosaic{suffix}.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    log.info("figure -> %s", out_fig)

    out_json = TABLES_DIR / f"fig2_independence{suffix}.json"
    out_json.write_text(json.dumps(stats, indent=1))
    log.info("stats -> %s", out_json)

    verdict = {
        "mi_pass": stats["test"]["normalized_mi"] < 0.15,
        "stability_pass": stab["mean_jaccard"] >= 0.75,
    }
    print(json.dumps({"fig2_verdict": verdict,
                      "test_mi": stats["test"]["normalized_mi"],
                      "mean_jaccard": stab["mean_jaccard"],
                      "n_clusters": K}, indent=1))


if __name__ == "__main__":
    main()
