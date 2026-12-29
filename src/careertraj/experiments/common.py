"""Fig 实验公用：嵌入 + 元数据 + 排名带 + split 标记的一次性装配。"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..paths import PLAYER_MATCHES_PARQUET, PROCESSED_DIR, STATE_WINDOWS_PARQUET
from ..split import load_splits

EMB_TAG = "pretrain_v2_best"


@lru_cache(maxsize=4)
def load_embedding_frame(tag: str = EMB_TAG,
                         windows_file: str = "state_windows.parquet") -> tuple[np.ndarray, pd.DataFrame]:
    """返回 (X [N,d], meta)。meta 含 window/player/日期/排名带/split/模态场地。"""
    X = np.load(PROCESSED_DIR / f"embeddings_{tag}.npy")
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{tag}_meta.parquet")

    win = pd.read_parquet(STATE_WINDOWS_PARQUET.with_name(windows_file))
    meta = meta.merge(
        win[["window_id", "player_name", "tour", "start_date", "end_date",
             "share__surface_Hard", "share__surface_Clay", "share__surface_Grass",
             "mean__won", "mean__opp_elo"]],
        on="window_id", how="left", validate="1:1",
    )

    # 窗口末场排名 -> 排名带
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=["player_id", "career_match_no", "rank"])
    pm = pm.rename(columns={"career_match_no": "end_career_match_no", "rank": "end_rank"})
    meta["player_id"] = meta["player_id"].astype(pm["player_id"].dtype)
    meta = meta.merge(pm, on=["player_id", "end_career_match_no"], how="left", validate="1:1")

    def band(r):
        if pd.isna(r):
            return "Unranked"
        if r <= 10:
            return "Top 10"
        if r <= 50:
            return "11-50"
        if r <= 100:
            return "51-100"
        return "100+"

    meta["rank_band"] = meta["end_rank"].map(band)

    def surface(row):
        shares = {"Hard": row["share__surface_Hard"], "Clay": row["share__surface_Clay"],
                  "Grass": row["share__surface_Grass"]}
        top, v = max(shares.items(), key=lambda kv: kv[1])
        return top if v >= 0.6 else "Mixed"

    meta["modal_surface"] = meta.apply(surface, axis=1)

    splits = load_splits()
    owner = {pid: s for s, ids in splits.items() for pid in ids}
    meta["split"] = meta["player_id"].astype(str).map(owner)
    assert len(meta) == len(X)
    return X, meta
