"""窗口簇标签：手工 state signature 上的 k-means（规格书 §3.2 对比任务的"同簇"定义）。

k-means 只在 train split 窗口上拟合，val/test 窗口只做 transform；
标签落盘 window_clusters.parquet（window_id -> cluster）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .paths import PROCESSED_DIR
from .split import load_splits
from .state_windows import STATE_WINDOWS_PARQUET, feature_columns

import os as _os
WINDOW_CLUSTERS_PARQUET = (PROCESSED_DIR / _os.environ["CAREERTRAJ_CLUSTERS"]
                           if _os.environ.get("CAREERTRAJ_CLUSTERS")
                           else PROCESSED_DIR / "window_clusters.parquet")


def build_clusters(n_clusters: int = 16, seed: int = 42, save: bool = True) -> pd.DataFrame:
    windows = pd.read_parquet(STATE_WINDOWS_PARQUET)
    feats = feature_columns(windows)
    splits = load_splits()
    train_ids = set(splits["train"])
    is_train = windows["player_id"].astype(str).isin(train_ids).to_numpy()

    X = windows[feats].to_numpy(dtype="float64")
    X = np.nan_to_num(X, nan=0.0)
    scaler = StandardScaler().fit(X[is_train])
    Z = scaler.transform(X)

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(Z[is_train])
    labels = km.predict(Z)
    out = windows[["window_id", "player_id"]].copy()
    out["cluster"] = labels
    if save:
        out.to_parquet(WINDOW_CLUSTERS_PARQUET, index=False)
        print(f"clusters saved -> {WINDOW_CLUSTERS_PARQUET} "
              f"(k={n_clusters}, sizes={np.bincount(labels).tolist()})")
    return out


def load_clusters(path=None) -> dict[str, int]:
    df = pd.read_parquet(path or WINDOW_CLUSTERS_PARQUET)
    return dict(zip(df["window_id"].astype(str), df["cluster"].astype(int)))


if __name__ == "__main__":
    build_clusters()
