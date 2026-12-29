"""Fig 1｜嵌入空间总览（对标 sOrganellomics 肝 vs 胰 PCA 分离）。

面板：(a) UMAP 按 tour 着色；(b) UMAP 按模态场地着色；(c) UMAP 按对手强度着色。
图注写 kNN 场地纯度（全窗口留一法）。PCA 侧报 R²(PC1 ~ Elo)。

用法：python -m careertraj.experiments.fig1
"""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import umap
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

from ..paths import FIGURES_DIR, TABLES_DIR
from .common import load_embedding_frame

log = logging.getLogger("fig1")


def knn_purity_all(X: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    keep = labels != "Mixed"
    Xk = X[keep]
    y = labels[keep]
    Xn = Xk / np.linalg.norm(Xk, axis=1, keepdims=True).clip(min=1e-9)
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -np.inf)
    nn_idx = np.argpartition(-sim, k, axis=1)[:, :k]
    return float((y[nn_idx] == y[:, None]).mean())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    X, meta = load_embedding_frame()
    log.info("windows: %d, dim: %d", len(X), X.shape[1])

    log.info("fitting UMAP ...")
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=42)
    Z = reducer.fit_transform(X)

    purity = knn_purity_all(X, meta["modal_surface"].to_numpy())

    # PCA 侧证：PC1 与 Elo（对手强度修正前用 mean__opp_elo 作强度参照）的关系
    pc1 = PCA(n_components=1, random_state=42).fit_transform(X).ravel()
    elo = meta["mean__opp_elo"].to_numpy()
    ok = ~np.isnan(elo)
    r2 = float(LinearRegression().fit(elo[ok].reshape(-1, 1), pc1[ok]).score(
        elo[ok].reshape(-1, 1), pc1[ok]))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    panels = [
        ("tour", {"ATP": "#1f77b4", "WTA": "#d62728"}, "Colored by tour"),
        ("modal_surface", {"Hard": "#2ca02c", "Clay": "#ff7f0e", "Grass": "#17becf",
                           "Mixed": "#bbbbbb"}, "Colored by modal surface"),
    ]
    for ax, (col, cmap, title) in zip(axes[:2], panels):
        for lab, color in cmap.items():
            m = (meta[col] == lab).to_numpy()
            ax.scatter(Z[m, 0], Z[m, 1], s=1.5, c=color, label=lab, alpha=0.5,
                       linewidths=0, rasterized=True)
        ax.set_title(title, fontsize=12)
        ax.legend(markerscale=6, fontsize=9, frameon=False)
        ax.set_xticks([]); ax.set_yticks([])
    sc = axes[2].scatter(Z[:, 0], Z[:, 1], s=1.5, c=elo, cmap="viridis", alpha=0.6,
                         linewidths=0, rasterized=True)
    axes[2].set_title("Colored by opponent strength (mean opp Elo)", fontsize=12)
    axes[2].set_xticks([]); axes[2].set_yticks([])
    plt.colorbar(sc, ax=axes[2], fraction=0.04, pad=0.02)
    fig.suptitle(
        f"CareerTraj state embedding space (n={len(X):,} windows) | "
        f"kNN surface purity = {purity:.3f} | R²(PC1 ~ opp Elo) = {r2:.3f}",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    out = FIGURES_DIR / "fig1_embedding_space.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("figure -> %s", out)

    stats = {
        "n_windows": int(len(X)),
        "knn_surface_purity_all": purity,
        "r2_pc1_opp_elo": r2,
        "tour_counts": meta["tour"].value_counts().to_dict(),
        "surface_counts": meta["modal_surface"].value_counts().to_dict(),
    }
    (TABLES_DIR / "fig1_stats.json").write_text(json.dumps(stats, indent=1))
    log.info("stats -> %s", TABLES_DIR / "fig1_stats.json")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
