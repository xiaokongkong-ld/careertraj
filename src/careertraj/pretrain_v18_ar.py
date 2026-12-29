"""自回归预训练臂（next-match prediction）：GPT 式目标，同骨干同数据。

与主模型唯一区别是预训练目标函数：因果注意力下预测下一场比赛的
numeric 特征（recon[t] → numeric[t+1]），无掩码重建、无动力学、无对比。
验证集损失 = 移位 token 预测误差，用于 best checkpoint 选择。
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .dataset import WindowTokenDataset, collate, numeric_channels, SURFACE_VOCAB, TIER_VOCAB
from .model_v6ar import CareerTrajModelV6AR
from .paths import PROJECT_ROOT, RESULTS_DIR

log = logging.getLogger("pretrain_ar")


def ar_loss(out, numeric, nan_mask):
    """recon[t] 预测 numeric[t+1]；有效位 = 目标非缺失。"""
    pred = out["recon"][:, :-1]
    tgt = numeric[:, 1:]
    valid = ~nan_mask[:, 1:]
    return F.smooth_l1_loss(pred[valid], tgt[valid])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / args.config).read_text(encoding="utf-8"))
    run_name = cfg["run_name"]
    torch.manual_seed(cfg["optim"]["seed"])
    np.random.seed(cfg["optim"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ws = cfg["data"]["window_size"]

    ds_tr = WindowTokenDataset("train", ws, clusters=None)
    ds_va = WindowTokenDataset("val", ws, clusters=None)
    dl_tr = DataLoader(ds_tr, batch_size=cfg["optim"]["batch_size"],
                       shuffle=True, collate_fn=collate, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=cfg["optim"]["batch_size"],
                       shuffle=False, collate_fn=collate, num_workers=0)

    mc = cfg["model"]
    model = CareerTrajModelV6AR(
        n_numeric=len(numeric_channels()), n_surface=len(SURFACE_VOCAB),
        n_tier=len(TIER_VOCAB), d_model=mc["d_model"], n_layers=mc["n_layers"],
        n_heads=mc["n_heads"], dim_ff=mc["dim_ff"], dropout=mc["dropout"],
        max_len=cfg["data"]["max_len"], proj_dim=mc["proj_dim"],
        days_idx=numeric_channels().index("days_since_prev"),
        init_half_life=mc.get("init_half_life", 15.0)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"],
                            weight_decay=cfg["optim"]["weight_decay"])
    total_epochs = cfg["optim"]["epochs"]
    steps_per_epoch = len(dl_tr)
    total_steps = total_epochs * steps_per_epoch
    warmup = cfg["optim"]["warmup_steps"]
    bf16 = cfg["optim"].get("bf16", True)

    def lr_at(step):
        if step < warmup:
            return cfg["optim"]["lr"] * step / max(warmup, 1)
        t = (step - warmup) / max(total_steps - warmup, 1)
        return cfg["optim"]["lr"] * 0.5 * (1 + math.cos(math.pi * t))

    best_val = float("inf")
    ckpt_path = RESULTS_DIR / "checkpoints" / f"{run_name}_best.pt"
    history = []
    for ep in range(1, total_epochs + 1):
        t0 = time.time()
        model.train()
        tr = 0.0
        nb = 0
        for step, batch in enumerate(dl_tr):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * steps_per_epoch - steps_per_epoch + step)
            num = batch["numeric"].to(device)
            with torch.amp.autocast("cuda", enabled=bf16, dtype=torch.bfloat16):
                out = model(num, batch["surface"].to(device),
                            batch["tier"].to(device),
                            pad_mask=batch["pad_mask"].to(device))
                loss = ar_loss(out, num, batch["nan_mask"].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr += float(loss.detach()); nb += 1
        model.eval()
        va, nv = 0.0, 0
        with torch.no_grad():
            for batch in dl_va:
                num = batch["numeric"].to(device)
                with torch.amp.autocast("cuda", enabled=bf16,
                                        dtype=torch.bfloat16):
                    out = model(num, batch["surface"].to(device),
                                batch["tier"].to(device),
                                pad_mask=batch["pad_mask"].to(device))
                    va += float(ar_loss(out, num, batch["nan_mask"].to(device)))
                nv += 1
        va /= max(nv, 1)
        log.info("epoch %d/%d | train %.4f | val %.5f | %ds",
                 ep, total_epochs, tr / max(nb, 1), va, int(time.time() - t0))
        history.append({"epoch": ep, "train": tr / max(nb, 1), "val": va})
        if va < best_val:
            best_val = va
            cfg_v6 = copy.deepcopy(cfg)
            cfg_v6["model"]["arch"] = "v6ar"
            torch.save({"model": model.state_dict(), "cfg": cfg_v6,
                        "epoch": ep, "val": {"ar": va}}, ckpt_path)
    cfg_v6 = copy.deepcopy(cfg)
    cfg_v6["model"]["arch"] = "v6ar"
    torch.save({"model": model.state_dict(), "cfg": cfg_v6,
                "epoch": total_epochs, "val": {"ar": va}},
               RESULTS_DIR / "checkpoints" / f"{run_name}_last.pt")
    (RESULTS_DIR / "tables" / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history, "best_val": best_val}, indent=1))
    log.info("best val: %.5f | checkpoint -> %s", best_val, ckpt_path)


if __name__ == "__main__":
    main()
