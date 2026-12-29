"""CareerTraj v14：Dynamical Drift Predictor（动力学泰勒展开）+ 时间对比损失。

决胜实验第 4 变体，与 v13_cond（pretrain_v11.py）同骨架/语料/预算，两处差异：

1. HorizonPredictor → DynamicalDriftPredictor：
   预测器输出速度场 v 与加速度场 a，未来状态由二阶泰勒展开给出
       s(t+Δ) = s(t) + Δ·v + ½Δ²·a   （Δ 连续，按 /60 缩放）
   —— 把"跨度条件化"从查表嵌入升级为可外推的连续动力学，
   评估跨度 90/120 是天然外推，而非未见过的嵌入槽位。

2. 时间对比损失（封死复制捷径）：
   以 anchor 自身当前状态为负样本、目标窗口状态为正样本，
       L_nce = softplus((cos(pred, s_t) - cos(pred, s_{t+Δ})) / τ)
   若模型走"复制当前状态"捷径，正负样本同分，该项直接把 loss 顶高。

ckpt 仍只存在线编码器、cfg.arch 改写为 "v6"，下游零改动兼容。
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from .dataset import SURFACE_VOCAB, TIER_VOCAB, WindowTokenDataset, numeric_channels
from .model_v6 import CareerTrajModelV6
from .paths import PROJECT_ROOT, RESULTS_DIR
from .pretrain_v11 import (DELTA_STEP, HorizonPairDataset, build_model,
                           collate_horizon, pair_loss)

log = logging.getLogger(__name__)


class DynamicalDriftPredictor(nn.Module):
    """(state) -> (v, a)；s(t+Δ) = s(t) + Δ·v + ½Δ²·a。Δ 连续（场数）。"""

    def __init__(self, d: int, hidden: int = 512, delta_scale: float = 60.0):
        super().__init__()
        self.delta_scale = delta_scale
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * d))

    def forward(self, x, deltas):
        v, a = self.net(x).chunk(2, dim=-1)
        dn = deltas.float().unsqueeze(-1) / self.delta_scale
        return x + dn * v + 0.5 * dn * dn * a


def temporal_nce(pred, pos_state, neg_state, tau: float):
    """pred 应比 anchor 自身状态更接近目标状态。"""
    p = F.normalize(pred, dim=-1)
    pos = (p * F.normalize(pos_state, dim=-1)).sum(-1)
    neg = (p * F.normalize(neg_state, dim=-1)).sum(-1)
    return F.softplus((neg - pos) / tau).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pretrain_v14_dyn_t2021.yaml")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / args.config).read_text(encoding="utf-8"))
    run_name = cfg["run_name"]
    torch.manual_seed(cfg["optim"]["seed"])
    np.random.seed(cfg["optim"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    jcfg = cfg["jepa"]
    jepa_w = float(jcfg.get("loss_weight", 1.0))
    nce_w = float(jcfg.get("nce_weight", 0.1))
    nce_tau = float(jcfg.get("nce_tau", 1e-4))
    dmin, dmax = jcfg["delta_min"], jcfg["delta_max"]
    eval_deltas = jcfg.get("eval_deltas", [20, 60, 90, 120])
    ws = cfg["data"]["window_size"]
    ds_tr = HorizonPairDataset("train", ws, dmin=dmin, dmax=dmax)
    ds_va = {d: HorizonPairDataset("val", ws, fixed_delta=d) for d in eval_deltas}
    if args.smoke:
        ds_tr.anchors = ds_tr.anchors[:2000]
        ds_tr._targets = ds_tr._targets[:2000]
        for d in ds_va:
            ds_va[d].anchors = ds_va[d].anchors[:200]
            ds_va[d]._targets = ds_va[d]._targets[:200]
        cfg["optim"]["epochs"] = 2

    dl_tr = DataLoader(ds_tr, batch_size=cfg["optim"]["batch_size"], shuffle=True,
                       collate_fn=collate_horizon, num_workers=0)
    dl_va = {d: DataLoader(v, batch_size=cfg["optim"]["batch_size"], shuffle=False,
                           collate_fn=collate_horizon) for d, v in ds_va.items()}

    online = build_model(cfg, device)
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    predictor = DynamicalDriftPredictor(cfg["model"]["d_model"]).to(device)

    use_mask = cfg.get("tasks", {}).get("mask_recon", {}).get("enabled", False)
    mask_ratio = cfg.get("tasks", {}).get("mask_recon", {}).get("mask_ratio", 0.15)
    mask_w = cfg.get("tasks", {}).get("mask_recon", {}).get("loss_weight", 1.0)
    log.info("v14 dynamical drift | train delta %d-%d | eval %s | nce w=%.3f tau=%.1e | mask: %s",
             dmin, dmax, eval_deltas, nce_w, nce_tau, use_mask)

    params = list(online.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["optim"]["lr"],
                            weight_decay=cfg["optim"]["weight_decay"])
    total_epochs = cfg["optim"]["epochs"]
    steps_per_epoch = len(dl_tr)
    total_steps = total_epochs * steps_per_epoch
    warmup = cfg["optim"]["warmup_steps"]

    def lr_at(step):
        if step < warmup:
            return cfg["optim"]["lr"] * step / max(warmup, 1)
        t = (step - warmup) / max(total_steps - warmup, 1)
        return cfg["optim"]["lr"] * 0.5 * (1 + math.cos(math.pi * t))

    ema_s, ema_e = jcfg["ema_start"], jcfg["ema_end"]
    bf16 = cfg["optim"].get("bf16", True)
    best_val = float("inf")
    ckpt_path = RESULTS_DIR / "checkpoints" / f"{run_name}_best.pt"
    history = []

    def ema_momentum(ep_frac):
        return ema_s + (ema_e - ema_s) * ep_frac

    for ep in range(1, total_epochs + 1):
        t0 = time.time()
        online.train(); predictor.train()
        tr_loss = tr_mask = tr_nce = 0.0
        nb = 0
        for step, (cur, tgt, deltas) in enumerate(dl_tr):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * steps_per_epoch - steps_per_epoch + step)
            deltas = deltas.to(device)
            with torch.amp.autocast("cuda", enabled=bf16, dtype=torch.bfloat16):
                out_o = online(
                    cur["numeric"].to(device), cur["surface"].to(device),
                    cur["tier"].to(device),
                    pad_mask=cur["pad_mask"].to(device))
                with torch.no_grad():
                    out_t = target(
                        tgt["numeric"].to(device), tgt["surface"].to(device),
                        tgt["tier"].to(device),
                        pad_mask=tgt["pad_mask"].to(device))
                pred = predictor(out_o["state"], deltas)
                l_pair = pair_loss(pred, out_t["state"].detach())
                l_nce = temporal_nce(pred, out_t["state"].detach(),
                                     out_o["state"].detach(), nce_tau)
                loss = jepa_w * l_pair + nce_w * l_nce
                if use_mask:
                    num = cur["numeric"].to(device)
                    B, L, C = num.shape
                    mr = torch.rand(B, L, device=device) < mask_ratio
                    out_m = online(num, cur["surface"].to(device),
                                   cur["tier"].to(device), masked_positions=mr,
                                   pad_mask=cur["pad_mask"].to(device))
                    valid = ~cur["nan_mask"].to(device)
                    l_mask = F.smooth_l1_loss(
                        out_m["recon"][valid], num[valid])
                    loss = loss + mask_w * l_mask
                    tr_mask += float(l_mask)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            m = ema_momentum(ep / total_epochs)
            with torch.no_grad():
                for pt, po in zip(target.parameters(), online.parameters()):
                    pt.mul_(m).add_(po.detach(), alpha=1 - m)
                for bt, bo in zip(target.buffers(), online.buffers()):
                    bt.copy_(bo)
            tr_loss += float(loss.detach()); tr_nce += float(l_nce); nb += 1
        # val：每个 eval delta 单独算
        online.eval(); predictor.eval()
        va = {}
        with torch.no_grad():
            for d, dl in dl_va.items():
                s, nv = 0.0, 0
                for cur, tgt, deltas in dl:
                    out_o = online(
                        cur["numeric"].to(device), cur["surface"].to(device),
                        cur["tier"].to(device),
                        pad_mask=cur["pad_mask"].to(device))
                    out_t = target(
                        tgt["numeric"].to(device), tgt["surface"].to(device),
                        tgt["tier"].to(device),
                        pad_mask=tgt["pad_mask"].to(device))
                    pred = predictor(out_o["state"], deltas.to(device))
                    s += float(pair_loss(pred, out_t["state"])); nv += 1
                va[d] = s / max(nv, 1)
        tr_l = tr_loss / max(nb, 1)
        va_in = float(np.mean([va[d] for d in eval_deltas if d <= dmax]))
        va_out = float(np.mean([va[d] for d in eval_deltas if d > dmax])) if any(
            d > dmax for d in eval_deltas) else float("nan")
        log.info("epoch %d/%d | train %.4f mask %.4f nce %.5f | val(in) %.4f val(out) %.4f | %s | %ds",
                 ep, total_epochs, tr_l, tr_mask / max(nb, 1), tr_nce / max(nb, 1),
                 va_in, va_out, {d: round(v, 5) for d, v in va.items()},
                 int(time.time() - t0))
        history.append({"epoch": ep, "train": tr_l, "nce": tr_nce / max(nb, 1),
                        "val_in": va_in, "val_out": va_out,
                        "val_by_delta": {str(d): v for d, v in va.items()}})
        if va_in < best_val:
            best_val = va_in
            cfg_v6 = copy.deepcopy(cfg)
            cfg_v6["model"]["arch"] = "v6"
            torch.save({"model": online.state_dict(), "cfg": cfg_v6,
                        "epoch": ep, "val": {"jepa_in": va_in, "jepa_out": va_out},
                        "target": target.state_dict(),
                        "predictor": predictor.state_dict()},
                       ckpt_path)
    # 最后一轮权重也存档：用于回答"长训练到底帮还是害"
    cfg_v6 = copy.deepcopy(cfg)
    cfg_v6["model"]["arch"] = "v6"
    last_path = RESULTS_DIR / "checkpoints" / f"{run_name}_last.pt"
    torch.save({"model": online.state_dict(), "cfg": cfg_v6,
                "epoch": total_epochs,
                "val": {"jepa_in": va_in, "jepa_out": va_out},
                "target": target.state_dict(),
                "predictor": predictor.state_dict()},
               last_path)
    log.info("last checkpoint -> %s", last_path)
    (RESULTS_DIR / "tables" / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history, "best_val": best_val}, indent=1))
    log.info("best val(in): %.5f | checkpoint -> %s", best_val, ckpt_path)


if __name__ == "__main__":
    main()
