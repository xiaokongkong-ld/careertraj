"""CareerTraj v15：阻尼泰勒动力学 + 动静子空间解耦。

相对 v14（dyn2）的两处变更：

1. 阻尼二阶项（防远期过冲）：
       s(t+Δ) = s(t) + Δ̃·v + (1 - e^{-γ·Δ̃²})·a,   Δ̃ = Δ/60
   γ 为可学习标量（init 1.0）。Δ̃≤1 时等价二阶泰勒；远期外推（90/120 场）
   加速度项饱和而非抛物线爆炸。

2. 动静子空间解耦：
   512 维状态切为 s_id = state[:384]（身份/打法，仅供遮蔽重建与下游读取）
   与 s_dyn = state[384:]（128d，仅供动力学 pair loss 与时间对比损失）。
   动力学损失不再被身份方差淹没，时间对比不必靠极小权重迁就重建。

ckpt 存完整 512d 在线编码器，arch=v6，下游零改动兼容。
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
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .paths import PROJECT_ROOT, RESULTS_DIR
from .pretrain_v11 import HorizonPairDataset, build_model, collate_horizon
from .pretrain_v14 import temporal_nce

log = logging.getLogger(__name__)

DYN_DIM = 128          # 动态子空间（state 的后 128 维）
DELTA_SCALE = 60.0


class DampedDriftPredictor(nn.Module):
    """s_dyn(t+Δ) = s_dyn + Δ̃·v + (1-e^{-γΔ̃²})·a。γ 可学习。"""

    def __init__(self, d: int = DYN_DIM, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * d))
        self.log_gamma = nn.Parameter(torch.zeros(1))  # γ = e^0 = 1

    def forward(self, x, deltas):
        v, a = self.net(x).chunk(2, dim=-1)
        dn = deltas.float().unsqueeze(-1) / DELTA_SCALE
        gamma = self.log_gamma.exp().clamp(max=20.0)
        damp = 1.0 - torch.exp(-gamma * dn * dn)
        return x + dn * v + damp * a


def pair_loss_dyn(pred, target):
    p = F.normalize(pred, dim=-1)
    t = F.normalize(target, dim=-1)
    return F.mse_loss(p, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pretrain_v15_dyn_full.yaml")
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
    nce_w = float(jcfg.get("nce_weight", 0.01))
    nce_tau = float(jcfg.get("nce_tau", 0.05))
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
    predictor = DampedDriftPredictor(DYN_DIM).to(device)

    use_mask = cfg.get("tasks", {}).get("mask_recon", {}).get("enabled", False)
    mask_ratio = cfg.get("tasks", {}).get("mask_recon", {}).get("mask_ratio", 0.15)
    mask_w = cfg.get("tasks", {}).get("mask_recon", {}).get("loss_weight", 1.0)
    log.info("v15 damped drift + dyn subspace(%d) | delta %d-%d | nce w=%.3f tau=%.2f",
             DYN_DIM, dmin, dmax, nce_w, nce_tau)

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
    if ckpt_path.exists():
        try:
            old = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            old_ep = old.get("epoch", "unknown")
        except Exception:
            old_ep = "unknown"
        backup = RESULTS_DIR / "checkpoints" / f"{run_name}_best_prev_ep{old_ep}.pt"
        ckpt_path.rename(backup)
        log.info("existing best archived -> %s", backup)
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
                so = out_o["state"][:, -DYN_DIM:]
                st = out_t["state"][:, -DYN_DIM:]
                pred = predictor(so, deltas)
                l_pair = pair_loss_dyn(pred, st.detach())
                l_nce = temporal_nce(pred, st.detach(), so.detach(), nce_tau)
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
                    pred = predictor(out_o["state"][:, -DYN_DIM:],
                                     deltas.to(device))
                    s += float(pair_loss_dyn(pred,
                                             out_t["state"][:, -DYN_DIM:]))
                    nv += 1
                va[d] = s / max(nv, 1)
        tr_l = tr_loss / max(nb, 1)
        va_in = float(np.mean([va[d] for d in eval_deltas if d <= dmax]))
        va_out = float(np.mean([va[d] for d in eval_deltas if d > dmax])) if any(
            d > dmax for d in eval_deltas) else float("nan")
        log.info("epoch %d/%d | train %.4f mask %.4f nce %.4f | val(in) %.5f val(out) %.5f | %s | gamma %.2f | %ds",
                 ep, total_epochs, tr_l, tr_mask / max(nb, 1),
                 tr_nce / max(nb, 1), va_in, va_out,
                 {d: round(v, 5) for d, v in va.items()},
                 float(predictor.log_gamma.exp()), int(time.time() - t0))
        history.append({"epoch": ep, "train": tr_l, "nce": tr_nce / max(nb, 1),
                        "val_in": va_in, "val_out": va_out,
                        "val_by_delta": {str(d): v for d, v in va.items()},
                        "gamma": float(predictor.log_gamma.exp())})
        if va_in < best_val:
            best_val = va_in
            cfg_v6 = copy.deepcopy(cfg)
            cfg_v6["model"]["arch"] = "v6"
            torch.save({"model": online.state_dict(), "cfg": cfg_v6,
                        "epoch": ep,
                        "val": {"jepa_in": va_in, "jepa_out": va_out},
                        "target": target.state_dict(),
                        "predictor": predictor.state_dict()},
                       ckpt_path)
    cfg_v6 = copy.deepcopy(cfg)
    cfg_v6["model"]["arch"] = "v6"
    last_path = RESULTS_DIR / "checkpoints" / f"{run_name}_last.pt"
    torch.save({"model": online.state_dict(), "cfg": cfg_v6,
                "epoch": total_epochs,
                "val": {"jepa_in": va_in, "jepa_out": va_out},
                "target": target.state_dict(),
                "predictor": predictor.state_dict()},
               last_path)
    (RESULTS_DIR / "tables" / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history, "best_val": best_val}, indent=1))
    log.info("best val(in): %.5f | checkpoint -> %s", best_val, ckpt_path)


if __name__ == "__main__":
    main()
