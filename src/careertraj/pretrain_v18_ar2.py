"""混合臂：因果编码器 + 自回归预测 + 因果掩码重建（AR + recon 联合目标）。

在 pretrain_v18_ar 的循环上加一个掩码重建损失：masked_positions 处用
mask token 替换输入，mask_head 在因果注意力下仅用过去信息重建原值。
验证损失 = AR 损失 + 重建损失，用于 best 选择。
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
from .pretrain_v18_ar import ar_loss

log = logging.getLogger("pretrain_ar2")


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
    mask_ratio = cfg.get("tasks", {}).get("mask_recon", {}).get("mask_ratio", 0.15)
    mask_w = cfg.get("tasks", {}).get("mask_recon", {}).get("loss_weight", 1.0)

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

    def batch_loss(batch, train: bool):
        num = batch["numeric"].to(device)
        surf = batch["surface"].to(device)
        tier = batch["tier"].to(device)
        pm = batch["pad_mask"].to(device)
        nm = batch["nan_mask"].to(device)
        out = model(num, surf, tier, pad_mask=pm)
        l_ar = ar_loss(out, num, nm)
        B, L, _ = num.shape
        mr = torch.rand(B, L, device=device) < mask_ratio
        out_m = model(num, surf, tier, masked_positions=mr, pad_mask=pm)
        sel = mr.unsqueeze(-1) & ~nm
        l_mask = F.smooth_l1_loss(out_m["maskrecon"][sel], num[sel])
        return l_ar + mask_w * l_mask, float(l_ar), float(l_mask)

    best_val = float("inf")
    ckpt_path = RESULTS_DIR / "checkpoints" / f"{run_name}_best.pt"
    history = []
    for ep in range(1, total_epochs + 1):
        t0 = time.time()
        model.train()
        tr = tr_ar = tr_mk = 0.0
        nb = 0
        for step, batch in enumerate(dl_tr):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * steps_per_epoch - steps_per_epoch + step)
            with torch.amp.autocast("cuda", enabled=bf16, dtype=torch.bfloat16):
                loss, l_ar, l_mk = batch_loss(batch, True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr += float(loss.detach()); tr_ar += l_ar; tr_mk += l_mk; nb += 1
        model.eval()
        va = va_ar = va_mk = 0.0
        nv = 0
        with torch.no_grad():
            for batch in dl_va:
                with torch.amp.autocast("cuda", enabled=bf16,
                                        dtype=torch.bfloat16):
                    loss, l_ar, l_mk = batch_loss(batch, False)
                va += float(loss); va_ar += l_ar; va_mk += l_mk; nv += 1
        va /= max(nv, 1)
        log.info("epoch %d/%d | train %.4f (ar %.4f mask %.4f) | val %.5f (ar %.4f mask %.4f) | %ds",
                 ep, total_epochs, tr / max(nb, 1), tr_ar / max(nb, 1),
                 tr_mk / max(nb, 1), va, va_ar / max(nv, 1), va_mk / max(nv, 1),
                 int(time.time() - t0))
        history.append({"epoch": ep, "train": tr / max(nb, 1), "val": va})
        if va < best_val:
            best_val = va
            cfg_v6 = copy.deepcopy(cfg)
            cfg_v6["model"]["arch"] = "v6ar"
            torch.save({"model": model.state_dict(), "cfg": cfg_v6,
                        "epoch": ep, "val": {"ar2": va}}, ckpt_path)
    cfg_v6 = copy.deepcopy(cfg)
    cfg_v6["model"]["arch"] = "v6ar"
    torch.save({"model": model.state_dict(), "cfg": cfg_v6,
                "epoch": total_epochs, "val": {"ar2": va}},
               RESULTS_DIR / "checkpoints" / f"{run_name}_last.pt")
    (RESULTS_DIR / "tables" / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history, "best_val": best_val}, indent=1))
    log.info("best val: %.5f | checkpoint -> %s", best_val, ckpt_path)


if __name__ == "__main__":
    main()
