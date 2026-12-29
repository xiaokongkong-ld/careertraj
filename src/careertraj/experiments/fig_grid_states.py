"""决胜实验专用：在网格任务的每个样本点 (player, ref_k) 上现场编码 L=60 窗口状态。

通用导出（state_windows_v2）的窗口端点与网格样本 ref_k 不对齐（~82% 缺失），
本脚本按 fig7_t5_shortlook 的同款做法：先收集全部样本点，逐个 checkpoint 编码，
保存 grid_states_{ckpt_stem}.npy / _meta.parquet，供 fig_grid_ablation 精确匹配。

用法：
  python -m careertraj.experiments.fig_grid_states --ckpts pretrain_v13_cond_t2021_best pretrain_v14_dyn_t2021_best
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..dataset import WindowTokenDataset, collate
from ..embed import build_model
from ..paths import PROCESSED_DIR, RESULTS_DIR
from .fig_grid_history_horizon import build_samples

log = logging.getLogger("fig_grid_states")
LOOKBACK = 60


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    samples = build_samples()
    uniq = samples[["player_id", "ref_k"]].drop_duplicates().reset_index(drop=True)
    uniq["player_id"] = uniq["player_id"].astype(str)
    uniq = uniq.rename(columns={"ref_k": "end_career_match_no"})
    uniq["end_career_match_no"] = uniq["end_career_match_no"].astype(int)
    uniq["window_id"] = [f"g{i}" for i in range(len(uniq))]
    tmp = PROCESSED_DIR / "fig_grid_states_windows.parquet"
    uniq.to_parquet(tmp, index=False)
    log.info("unique sample points: %d", len(uniq))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for stem in args.ckpts:
        npy = PROCESSED_DIR / f"grid_states_{stem}.npy"
        meta_p = PROCESSED_DIR / f"grid_states_{stem}_meta.parquet"
        if npy.exists() and meta_p.exists():
            log.info("cache hit: %s", npy)
            continue
        ckpt = torch.load(RESULTS_DIR / "checkpoints" / f"{stem}.pt",
                          map_location=device, weights_only=False)
        model = build_model(ckpt, device)
        ds = WindowTokenDataset("all", LOOKBACK, clusters=None,
                                windows_path=str(tmp))
        dl = DataLoader(ds, batch_size=1024, shuffle=False, collate_fn=collate,
                        num_workers=0)
        embs = []
        with torch.no_grad():
            for i, batch in enumerate(dl):
                out = model(batch["numeric"].to(device),
                            batch["surface"].to(device),
                            batch["tier"].to(device),
                            pad_mask=batch["pad_mask"].to(device))
                embs.append(out["state"].cpu().numpy().astype("float32"))
                if i % 50 == 0:
                    log.info("%s batch %d/%d", stem, i, len(dl))
        X = np.concatenate(embs)
        meta = ds.windows[["window_id", "player_id",
                           "end_career_match_no"]].copy()
        meta["player_id"] = meta["player_id"].astype(str)
        np.save(npy, X)
        meta.to_parquet(meta_p, index=False)
        log.info("saved %s %s", X.shape, npy)


if __name__ == "__main__":
    main()
