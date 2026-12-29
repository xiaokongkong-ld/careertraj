"""CareerTraj v8：JEPA 式"预测未来"预训练（世界模型方向）。

与 v7（mask 重建）的唯一差异是目标函数：
- 在线编码器（v6 架构）编码当前窗口 state_o；
- 目标编码器（在线的 EMA 副本，stop-gradient）编码**未来窗口**（同一选手、
  end + delta 场的窗口）得到 state_t；
- 预测头从 state_o 预测 state_t，loss = MSE（双方归一化，等价 cosine）；
- EMA 动量从 ema_start 线性升到 ema_end；
- ckpt 只存在线编码器权重、cfg.arch 改写为 "v6"——embed/fig6/fig7 全部
  无修改直接兼容。

数据管线（窗口/scaler/词表/splits）与 v7 完全复用（环境变量覆盖）。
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
from .paths import PROJECT_ROOT, RESULTS_DIR, STATE_WINDOWS_PARQUET

log = logging.getLogger(__name__)


class PairDataset(Dataset):
    """(当前窗口, 未来窗口) 对。未来窗口 = 同一选手 end + delta 场。"""

    def __init__(self, split: str, window_size: int, delta: int = 20):
        self.base = WindowTokenDataset(split, window_size, clusters=None)
        win = self.base.windows
        pairs = []
        for pid, g in win.groupby("player_id"):
            ends = np.sort(g["end_career_match_no"].unique())
            idx = {int(e): i for i, e in enumerate(g["end_career_match_no"].to_numpy())}
            for e in ends:
                tgt = int(e) + delta
                if tgt in idx:
                    pairs.append((str(pid), int(e), idx[int(e)], idx[tgt]))
        self.pairs = pairs
        self._by_player = self.base._by_player
        self.window_size = window_size
        self.delta = delta

    def __len__(self):
        return len(self.pairs)

    def _slice(self, pid: str, end: int) -> dict:
        g = self._by_player[pid]
        seq = g.loc[:end].tail(self.window_size)
        chans = self.base.chans
        num = seq[chans].to_numpy(dtype="float32")
        nan_mask = np.isnan(num)
        num = np.where(nan_mask, 0.0, num)
        surf = seq["surface_idx"].to_numpy(dtype="int64")
        tier = seq["tier_idx"].to_numpy(dtype="int64")
        n = len(seq)
        if n < self.window_size:
            p = self.window_size - n
            num = np.vstack([np.zeros((p, num.shape[1]), dtype="float32"), num])
            nan_mask = np.vstack([np.ones((p, nan_mask.shape[1]), bool), nan_mask])
            surf = np.concatenate([np.zeros(p, dtype="int64"), surf])
            tier = np.concatenate([np.zeros(p, dtype="int64"), tier])
            pad_mask = np.concatenate([np.ones(p, bool), np.zeros(n, bool)])
        else:
            pad_mask = np.zeros(self.window_size, dtype=bool)
        return {
            "numeric": torch.from_numpy(num.copy()),
            "nan_mask": torch.from_numpy(nan_mask.copy()),
            "surface": torch.from_numpy(surf.copy()),
            "tier": torch.from_numpy(tier.copy()),
            "pad_mask": torch.from_numpy(pad_mask.copy()),
        }

    def __getitem__(self, i: int):
        pid, e, i_cur, i_tgt = self.pairs[i]
        return self._slice(pid, e), self._slice(pid, e + self.delta)


def collate_pairs(batch):
    cur = [b[0] for b in batch]
    tgt = [b[1] for b in batch]

    def stack(items):
        return {
            "numeric": torch.stack([it["numeric"] for it in items]),
            "nan_mask": torch.stack([it["nan_mask"] for it in items]),
            "surface": torch.stack([it["surface"] for it in items]),
            "tier": torch.stack([it["tier"] for it in items]),
            "pad_mask": torch.stack([it["pad_mask"] for it in items]),
        }
    return stack(cur), stack(tgt)


def build_model(cfg: dict, device: str) -> CareerTrajModelV6:
    chans = numeric_channels()
    m = cfg["model"]
    kwargs = dict(
        n_numeric=len(chans), n_surface=len(SURFACE_VOCAB), n_tier=len(TIER_VOCAB),
        d_model=m["d_model"], n_layers=m["n_layers"], n_heads=m["n_heads"],
        dim_ff=m["dim_ff"], dropout=m["dropout"], max_len=cfg["data"]["max_len"],
        proj_dim=m["proj_dim"], days_idx=chans.index("days_since_prev"),
        init_half_life=m.get("init_half_life", 15.0),
    )
    return CareerTrajModelV6(**kwargs).to(device)


class Predictor(nn.Module):
    def __init__(self, d: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d))

    def forward(self, x):
        return self.net(x)


def pair_loss(pred, target):
    p = F.normalize(pred, dim=-1)
    t = F.normalize(target, dim=-1)
    return F.mse_loss(p, t)


def make_target(out_t_state, out_o_state, residual: bool):
    """JEPA 目标向量。residual=True 时预测状态变化量（未来-当前），
    彻底堵死恒等映射捷径；双方 stop-grad。"""
    if residual:
        return (out_t_state - out_o_state).detach()
    return out_t_state.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pretrain_v8.yaml")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / args.config).read_text(encoding="utf-8"))
    run_name = cfg["run_name"]
    torch.manual_seed(cfg["optim"]["seed"])
    np.random.seed(cfg["optim"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    delta = cfg["jepa"]["delta"]
    ds_tr = PairDataset("train", cfg["data"]["window_size"], delta)
    ds_va = PairDataset("val", cfg["data"]["window_size"], delta)
    if args.smoke:
        ds_tr.pairs = ds_tr.pairs[:2000]
        ds_va.pairs = ds_va.pairs[:500]
        cfg["optim"]["epochs"] = 2
    log.info("pairs: train=%d val=%d (delta=%d)", len(ds_tr), len(ds_va), delta)

    dl_tr = DataLoader(ds_tr, batch_size=cfg["optim"]["batch_size"], shuffle=True,
                       collate_fn=collate_pairs, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=cfg["optim"]["batch_size"], shuffle=False,
                       collate_fn=collate_pairs, num_workers=0)

    online = build_model(cfg, device)
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    predictor = Predictor(cfg["model"]["d_model"]).to(device)

    use_mask = cfg.get("tasks", {}).get("mask_recon", {}).get("enabled", False)
    mask_ratio = cfg.get("tasks", {}).get("mask_recon", {}).get("mask_ratio", 0.15)
    mask_w = cfg.get("tasks", {}).get("mask_recon", {}).get("loss_weight", 1.0)
    log.info("JEPA delta=%d | mask_recon ablation: %s", delta, use_mask)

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

    ema_s, ema_e = cfg["jepa"]["ema_start"], cfg["jepa"]["ema_end"]
    residual = cfg["jepa"].get("residual", False)
    log.info("JEPA residual target: %s", residual)
    bf16 = cfg["optim"].get("bf16", True)
    best_val = float("inf")
    ckpt_path = RESULTS_DIR / "checkpoints" / f"{run_name}_best.pt"
    history = []

    def ema_momentum(ep_frac):
        return ema_s + (ema_e - ema_s) * ep_frac

    for ep in range(1, total_epochs + 1):
        t0 = time.time()
        online.train(); predictor.train()
        tr_loss = tr_mask = 0.0
        nb = 0
        for step, (cur, tgt) in enumerate(dl_tr):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * steps_per_epoch - steps_per_epoch + step)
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
                pred = predictor(out_o["state"])
                loss = pair_loss(pred, make_target(out_t["state"], out_o["state"], residual))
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
            # EMA 目标编码器
            m = ema_momentum(ep / total_epochs)
            with torch.no_grad():
                for pt, po in zip(target.parameters(), online.parameters()):
                    pt.mul_(m).add_(po.detach(), alpha=1 - m)
                for bt, bo in zip(target.buffers(), online.buffers()):
                    bt.copy_(bo)
            tr_loss += float(loss.detach()); nb += 1
        # val
        online.eval(); predictor.eval()
        va_loss = 0.0; nv = 0
        with torch.no_grad():
            for cur, tgt in dl_va:
                out_o = online(
                    cur["numeric"].to(device), cur["surface"].to(device),
                    cur["tier"].to(device),
                    pad_mask=cur["pad_mask"].to(device))
                out_t = target(
                    tgt["numeric"].to(device), tgt["surface"].to(device),
                    tgt["tier"].to(device),
                    pad_mask=tgt["pad_mask"].to(device))
                pred = predictor(out_o["state"])
                va_loss += float(pair_loss(
                    pred, make_target(out_t["state"], out_o["state"], residual))); nv += 1
        tr_l = tr_loss / max(nb, 1); va_l = va_loss / max(nv, 1)
        log.info("epoch %d/%d | train jepa %.4f mask %.4f | val jepa %.4f | %ds",
                 ep, total_epochs, tr_l, tr_mask / max(nb, 1), va_l,
                 int(time.time() - t0))
        history.append({"epoch": ep, "train": tr_l, "val": va_l})
        if va_l < best_val:
            best_val = va_l
            # ckpt 保存为 v6 兼容格式：只存在线编码器 + arch 改写
            cfg_v6 = copy.deepcopy(cfg)
            cfg_v6["model"]["arch"] = "v6"
            torch.save({"model": online.state_dict(), "cfg": cfg_v6,
                        "epoch": ep, "val": {"jepa": va_l},
                        "target": target.state_dict(),
                        "predictor": predictor.state_dict()},
                       ckpt_path)
    (RESULTS_DIR / "tables" / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history, "best_val": best_val}, indent=1))
    log.info("best val jepa: %.4f | checkpoint -> %s", best_val, ckpt_path)


if __name__ == "__main__":
    main()
