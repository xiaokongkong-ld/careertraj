"""CareerTraj v20：v19sc（单时钟 + 低秩动态子空间）+ 两个加难自监督目标。

在 v19sc 基座上新增，二者都只用免费标签、不改变下游 512d 状态接口：

1. 场地遮蔽（surface cloze）
   随机把窗口内 15% 比赛的 surface embedding 换成可学习 mask 向量，
   模型必须从数值统计签名（红土 ace 少、回合长等）推断场地：
   surface_head(token_h) -> CE(真实场地)。
   强迫 token 表征携带“场地条件下的表现签名”，直接利好 T2 单场预测。

2. 前瞻可观测统计头（forward stats head）
   从当前 512d 状态 + 跨度 Δm 预测未来窗口 24 个数值通道的均值
   （z-score 空间）：胜负、盘数、局数、发球/接发统计……
   给抽象潜状态一个可解释锚点，增加监督信号密度。

结构 = v19sc：z = P s（P 64x512 正交初始化 + 正交惩罚），
ẑ = z + (Δm/60)·u_m(z)。pair/NCE 在 z 空间计算。

ckpt 与下游兼容：model 键 = V6 + {surface_mask_emb, surface_head.*}，
embed.py 以 strict=False 加载；fwd_head 单独存于 ckpt["fwd_head"]。

环境变量：
  CAREERTRAJ_LOWRANK_R   子空间维数（默认 64）
  CAREERTRAJ_ORTH_W      正交约束权重（默认 0.1）
  CAREERTRAJ_SURF_W      场地遮蔽损失权重（默认 0.5）
  CAREERTRAJ_SURF_P      场地遮蔽概率（默认 0.15）
  CAREERTRAJ_FWD_W       前瞻统计损失权重（默认 0.5）
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from . import pretrain_v15
from .dataset import SURFACE_VOCAB, TIER_VOCAB, numeric_channels
from .model_v6 import CareerTrajModelV6
from .paths import PROJECT_ROOT, RESULTS_DIR
from .pretrain_v11 import HorizonPairDataset, build_model, collate_horizon
from .pretrain_v15 import DELTA_SCALE, temporal_nce as _nce_base

log = logging.getLogger(__name__)

R = int(os.environ.get("CAREERTRAJ_LOWRANK_R", "64"))
ORTH_W = float(os.environ.get("CAREERTRAJ_ORTH_W", "0.1"))
SURF_W = float(os.environ.get("CAREERTRAJ_SURF_W", "0.5"))
SURF_P = float(os.environ.get("CAREERTRAJ_SURF_P", "0.15"))
FWD_W = float(os.environ.get("CAREERTRAJ_FWD_W", "0.5"))
D_FULL = 512


# ---------------------------------------------------------------- 模型
class ModelV20(CareerTrajModelV6):
    """V6 + 场地遮蔽向量 + 场地分类头。forward 多一个可选 surface_mask_positions。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n_surface = kwargs.get("n_surface") or args[1]
        self.n_surface = n_surface
        self.surface_mask_emb = nn.Parameter(torch.randn(self.d_model) * 0.02)
        self.surface_head = nn.Linear(self.d_model, n_surface)

    def forward(self, numeric, surface, tier, masked_positions=None,
                pad_mask=None, surface_mask_positions=None):
        B, L, _ = numeric.shape
        x = numeric
        if masked_positions is not None:
            mask_vec = self.mask_token.to(x.dtype).view(1, 1, -1).expand_as(x)
            x = torch.where(masked_positions.unsqueeze(-1), mask_vec, x)
        surf_e = self.surface_emb(surface)
        if surface_mask_positions is not None:
            mv = self.surface_mask_emb.to(surf_e.dtype).view(1, 1, -1)
            surf_e = torch.where(surface_mask_positions.unsqueeze(-1),
                                 mv.expand_as(surf_e), surf_e)
        h = self.num_proj(x) + surf_e + self.tier_emb(tier)
        if self.days_idx >= 0:
            t = numeric[:, :, self.days_idx: self.days_idx + 1]
            h = h + self.time2vec(t.to(h.dtype))
        cls = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, h], dim=1)
        h = self.emb_norm(self.emb_dropout(h))
        from .model_v6 import _rope_angles
        cos, sin = _rope_angles(h.size(1), self.d_model // self.n_heads,
                                h.device, h.dtype)
        attn_bias = self._attn_bias(h.size(1), pad_mask, h.device, h.dtype)
        for blk in self.blocks:
            h = blk(h, cos, sin, attn_bias)
        h = self.final_norm(h)
        return {
            "state": h[:, 0],
            "token_h": h[:, 1:],
            "recon": self.recon_head(h[:, 1:]),
            "proj": F.normalize(self.proj_head(h[:, 0]), dim=-1),
            "surf_logits": self.surface_head(h[:, 1:]),
        }


class LowRankPredictor(nn.Module):
    """单时钟：z = P s；ẑ = z + (Δm/60)·u(z)。"""

    def __init__(self, d: int = D_FULL, hidden: int = 256, r: int = R):
        super().__init__()
        self.r = r
        self.proj = nn.Parameter(torch.empty(r, d))
        nn.init.orthogonal_(self.proj)
        self.u = nn.Sequential(
            nn.Linear(r, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, r))
        self.log_gamma = nn.Parameter(torch.zeros(1))  # 兼容日志

    def orth_penalty(self):
        g = self.proj @ self.proj.T
        eye = torch.eye(self.r, device=g.device, dtype=g.dtype)
        return (g - eye).norm(p="fro") ** 2

    def forward(self, x, deltas):
        z = x @ self.proj.T
        dm = deltas.float().unsqueeze(-1) / DELTA_SCALE
        return z + dm * self.u(z)


class FwdStatsHead(nn.Module):
    """[state, Δ̂m] -> 未来窗口数值通道均值（z-score 空间）。"""

    def __init__(self, d: int = D_FULL, n_chan: int = 24, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + 1, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_chan))

    def forward(self, state, deltas):
        dm = deltas.float().unsqueeze(-1) / DELTA_SCALE
        return self.net(torch.cat([state, dm], dim=-1))


# ---------------------------------------------------------------- 损失（z 空间）
_PRED: LowRankPredictor | None = None


def _to_z(x):
    if x.shape[-1] == _PRED.r:
        return x
    return x @ _PRED.proj.T


def pair_loss_lowrank(pred, target):
    p = F.normalize(pred, dim=-1)
    t = F.normalize(_to_z(target), dim=-1)
    base = F.mse_loss(p, t)
    if pred.requires_grad:
        return base + ORTH_W * _PRED.orth_penalty()
    return base


def temporal_nce_lowrank(pred, pos_state, neg_state, tau: float):
    p = F.normalize(pred, dim=-1)
    pos = (p * F.normalize(_to_z(pos_state), dim=-1)).sum(-1)
    neg = (p * F.normalize(_to_z(neg_state), dim=-1)).sum(-1)
    return F.softplus((neg - pos) / tau).mean()


def collate_v20(batch):
    """v11 collate + tgt 窗口可观测统计均值标签。"""
    cur, tgt, deltas = collate_horizon(batch)
    num = tgt["numeric"]                       # [B, L, C]
    valid = (~tgt["nan_mask"]) & (~tgt["pad_mask"].unsqueeze(-1))
    cnt = valid.sum(dim=1).clamp(min=1)        # [B, C]
    tgt["stats_mean"] = (num * valid).sum(dim=1) / cnt
    return cur, tgt, deltas


# ---------------------------------------------------------------- 主流程
def main():
    global _PRED
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pretrain_v20_main.yaml")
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
                       collate_fn=collate_v20, num_workers=0)
    dl_va = {d: DataLoader(v, batch_size=cfg["optim"]["batch_size"], shuffle=False,
                           collate_fn=collate_horizon) for d, v in ds_va.items()}

    # 模型：ModelV20 替换 build_model 的 V6
    mcfg = cfg["model"]
    online = ModelV20(
        n_numeric=len(numeric_channels()), n_surface=len(SURFACE_VOCAB),
        n_tier=len(TIER_VOCAB), d_model=mcfg["d_model"],
        n_layers=mcfg["n_layers"], n_heads=mcfg["n_heads"],
        dim_ff=mcfg["dim_ff"], dropout=mcfg["dropout"],
        max_len=cfg["data"]["max_len"], proj_dim=mcfg["proj_dim"],
        days_idx=numeric_channels().index("days_since_prev"),
        init_half_life=mcfg.get("init_half_life", 15.0)).to(device)
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    predictor = LowRankPredictor(D_FULL).to(device)
    _PRED = predictor
    n_chan = len(numeric_channels())
    fwd_head = FwdStatsHead(D_FULL, n_chan).to(device)

    use_mask = cfg.get("tasks", {}).get("mask_recon", {}).get("enabled", False)
    mask_ratio = cfg.get("tasks", {}).get("mask_recon", {}).get("mask_ratio", 0.15)
    mask_w = cfg.get("tasks", {}).get("mask_recon", {}).get("loss_weight", 1.0)
    log.info("v20 low-rank r=%d single-clock | +surface cloze(p=%.2f,w=%.2f) "
             "+fwd stats(w=%.2f) | delta %d-%d",
             R, SURF_P, SURF_W, FWD_W, dmin, dmax)

    params = (list(online.parameters()) + list(predictor.parameters())
              + list(fwd_head.parameters()))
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
        online.train(); predictor.train(); fwd_head.train()
        tr_loss = tr_mask = tr_nce = tr_surf = tr_fwd = 0.0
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
                so = out_o["state"]
                st = out_t["state"]
                pred = predictor(so, deltas)
                l_pair = pair_loss_lowrank(pred, st.detach())
                l_nce = temporal_nce_lowrank(pred, st.detach(), so.detach(), nce_tau)
                loss = jepa_w * l_pair + nce_w * l_nce
                # 前瞻可观测统计
                l_fwd = F.smooth_l1_loss(
                    fwd_head(so, deltas), tgt["stats_mean"].to(device))
                loss = loss + FWD_W * l_fwd
                tr_fwd += float(l_fwd.detach())
                if use_mask:
                    num = cur["numeric"].to(device)
                    surf = cur["surface"].to(device)
                    B, L, C = num.shape
                    mr = torch.rand(B, L, device=device) < mask_ratio
                    smr = (torch.rand(B, L, device=device) < SURF_P) & \
                        (~cur["pad_mask"].to(device))
                    out_m = online(num, surf,
                                   cur["tier"].to(device), masked_positions=mr,
                                   pad_mask=cur["pad_mask"].to(device),
                                   surface_mask_positions=smr)
                    valid = ~cur["nan_mask"].to(device)
                    l_mask = F.smooth_l1_loss(
                        out_m["recon"][valid], num[valid])
                    loss = loss + mask_w * l_mask
                    tr_mask += float(l_mask)
                    if smr.any():
                        l_surf = F.cross_entropy(
                            out_m["surf_logits"][smr].float(), surf[smr])
                        loss = loss + SURF_W * l_surf
                        tr_surf += float(l_surf)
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
        online.eval(); predictor.eval(); fwd_head.eval()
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
                    s += float(pair_loss_lowrank(pred, out_t["state"]))
                    nv += 1
                va[d] = s / max(nv, 1)
        tr_l = tr_loss / max(nb, 1)
        va_in = float(np.mean([va[d] for d in eval_deltas if d <= dmax]))
        va_out = float(np.mean([va[d] for d in eval_deltas if d > dmax])) if any(
            d > dmax for d in eval_deltas) else float("nan")
        log.info("epoch %d/%d | train %.4f mask %.4f nce %.4f surf %.4f fwd %.4f "
                 "| val(in) %.5f val(out) %.5f | %s | %ds",
                 ep, total_epochs, tr_l, tr_mask / max(nb, 1),
                 tr_nce / max(nb, 1), tr_surf / max(nb, 1), tr_fwd / max(nb, 1),
                 va_in, va_out,
                 {d: round(v, 5) for d, v in va.items()}, int(time.time() - t0))
        history.append({"epoch": ep, "train": tr_l, "nce": tr_nce / max(nb, 1),
                        "surf": tr_surf / max(nb, 1), "fwd": tr_fwd / max(nb, 1),
                        "val_in": va_in, "val_out": va_out,
                        "val_by_delta": {str(d): v for d, v in va.items()}})
        if va_in < best_val:
            best_val = va_in
            cfg_v6 = copy.deepcopy(cfg)
            cfg_v6["model"]["arch"] = "v6"
            torch.save({"model": online.state_dict(), "cfg": cfg_v6,
                        "epoch": ep,
                        "val": {"jepa_in": va_in, "jepa_out": va_out},
                        "target": target.state_dict(),
                        "predictor": predictor.state_dict(),
                        "fwd_head": fwd_head.state_dict()},
                       ckpt_path)
    cfg_v6 = copy.deepcopy(cfg)
    cfg_v6["model"]["arch"] = "v6"
    last_path = RESULTS_DIR / "checkpoints" / f"{run_name}_last.pt"
    torch.save({"model": online.state_dict(), "cfg": cfg_v6,
                "epoch": total_epochs,
                "val": {"jepa_in": va_in, "jepa_out": va_out},
                "target": target.state_dict(),
                "predictor": predictor.state_dict(),
                "fwd_head": fwd_head.state_dict()},
               last_path)
    (RESULTS_DIR / "tables" / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history, "best_val": best_val}, indent=1))
    log.info("best val(in): %.5f | checkpoint -> %s", best_val, ckpt_path)


if __name__ == "__main__":
    main()
