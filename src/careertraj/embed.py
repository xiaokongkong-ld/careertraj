"""导出基座模型的全窗口 state embedding（Fig 实验与 CareerBench 的统一输入）。

产物：
  data/processed/embeddings_{tag}.npy      —— float32 [N, d]
  data/processed/embeddings_{tag}_meta.parquet —— window_id 等元信息（与 npy 行对齐）

用法：python -m careertraj.embed [--ckpt results/checkpoints/pretrain_v2_best.pt]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import SURFACE_VOCAB, TIER_VOCAB, WindowTokenDataset, collate, numeric_channels
from .paths import PROCESSED_DIR, RESULTS_DIR

log = logging.getLogger("embed")


def build_model(ckpt: dict, device: str) -> torch.nn.Module:
    cfg = ckpt["cfg"]
    kwargs = dict(
        n_numeric=len(numeric_channels()),
        n_surface=len(SURFACE_VOCAB),
        n_tier=len(TIER_VOCAB),
        d_model=cfg["model"]["d_model"],
        n_layers=cfg["model"]["n_layers"],
        n_heads=cfg["model"]["n_heads"],
        dim_ff=cfg["model"]["dim_ff"],
        dropout=cfg["model"]["dropout"],
        max_len=cfg["data"]["max_len"],
        proj_dim=cfg["model"]["proj_dim"],
    )
    arch = cfg["model"].get("arch", "v1")
    if arch in ("v2", "v3"):
        if arch == "v3":
            from .model_v3 import CareerTrajModelV3 as Cls

            for k in ("level_channels", "next_channels", "adv_lambda"):
                if k in cfg["model"]:
                    kwargs[k] = cfg["model"][k]
        else:
            from .model_v2 import CareerTrajModelV2 as Cls
        kwargs["days_idx"] = numeric_channels().index("days_since_prev")
    elif arch == "v6":
        from .model_v6 import CareerTrajModelV6 as Cls
        kwargs["days_idx"] = numeric_channels().index("days_since_prev")
        if "init_half_life" in cfg["model"]:
            kwargs["init_half_life"] = cfg["model"]["init_half_life"]
    elif arch == "v6ar":
        from .model_v6ar import CareerTrajModelV6AR as Cls
        kwargs["days_idx"] = numeric_channels().index("days_since_prev")
        if "init_half_life" in cfg["model"]:
            kwargs["init_half_life"] = cfg["model"]["init_half_life"]
    elif arch == "v4":
        from .model_v4 import CareerTrajModelV4 as Cls
        kwargs["days_idx"] = numeric_channels().index("days_since_prev")
        kwargs["n_opp"] = cfg["model"].get("n_opp", 4096)
    elif arch == "v5":
        from .model_v5 import CareerTrajModelV5 as Cls
        kwargs["days_idx"] = numeric_channels().index("days_since_prev")
        kwargs["n_opp"] = cfg["model"].get("n_opp", 4096)
        for k in ("plr_k", "plr_m", "plr_sigma"):
            if k in cfg["model"]:
                kwargs[k] = cfg["model"][k]
    else:
        from .model import CareerTrajModel as Cls
    model = Cls(**kwargs).to(device)
    model.load_state_dict(ckpt["model"], strict=False)  # 兼容 v20+ 外挂自监督头
    return model.eval()


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(RESULTS_DIR / "checkpoints" / "pretrain_v2_best.pt"))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--windows", default=None, help="窗口 parquet（默认 2010+ 主集）")
    parser.add_argument("--tag", default=None, help="输出名后缀")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    tag = Path(args.ckpt).stem + (args.tag or "")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(ckpt, device)

    ds = WindowTokenDataset("all", ckpt["cfg"]["data"]["window_size"], clusters=None,
                            windows_path=args.windows)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    embs = []
    arch = ckpt["cfg"]["model"].get("arch")
    is_v4 = arch in ("v4", "v5")
    for batch in dl:
        mkwargs = {}
        if is_v4 and "opp_idx" in batch:
            mkwargs["opp"] = batch["opp_idx"].to(device)
        if arch in ("v6", "v6ar"):
            mkwargs["pad_mask"] = batch["pad_mask"].to(device)
        out = model(
            batch["numeric"].to(device),
            batch["surface"].to(device),
            batch["tier"].to(device),
            **mkwargs,
        )
        embs.append(out["state"].cpu().numpy().astype("float32"))
    X = np.concatenate(embs)
    meta = ds.windows[["window_id", "player_id", "end_career_match_no"]].copy()
    npy = PROCESSED_DIR / f"embeddings_{tag}.npy"
    np.save(npy, X)
    meta.to_parquet(PROCESSED_DIR / f"embeddings_{tag}_meta.parquet", index=False)
    log.info("embeddings %s -> %s (+meta), %d windows", X.shape, npy, len(meta))


if __name__ == "__main__":
    main()
