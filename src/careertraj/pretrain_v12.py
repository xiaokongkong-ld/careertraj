"""CareerTraj v12：审稿消融——随机跨度采样但预测器不接收跨度（blind JEPA）。

与 v11 完全一致的训练协议（随机 delta ∈ [10,60]），唯一差异：
`jepa.condition_on_delta: false` 时预测器拿不到跨度——检验跨度条件化本身的价值。

以下为 v11 原文档：

与 v9（固定 delta=20 JEPA + mask 重建）的唯一差异：
- 训练时每个 anchor 随机采样预测跨度 delta ∈ [delta_min, delta_max]（步长 5），
  预测器额外接收 delta 的嵌入——给定当前状态和跨度，预测跨场后的状态，
  即一个可按 horizon 查询的生涯世界模型；
- 验证集在多个 delta 上分别评估（含训练未见过的外推跨度），
  直接量化 horizon 泛化；
- 残差目标已在 v10r 证明坍缩，本版固定用绝对目标 + 重建锚。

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

log = logging.getLogger(__name__)

DELTA_STEP = 5


class HorizonPairDataset(Dataset):
    """anchor 窗口 + 随机跨度采样。train：delta ∈ [dmin, dmax]；
    评估模式（fixed_delta!=None）：固定 delta 的确定配对（同 v8 口径）。"""

    def __init__(self, split: str, window_size: int,
                 dmin: int = 10, dmax: int = 60, fixed_delta: int | None = None):
        self.base = WindowTokenDataset(split, window_size, clusters=None)
        win = self.base.windows
        self.window_size = window_size
        self.fixed_delta = fixed_delta
        self.deltas = np.arange(dmin, dmax + 1, DELTA_STEP)
        self.anchors = []          # (pid, end)
        self._targets: list[tuple[np.ndarray, np.ndarray]] = []  # per anchor: (ends, rows)
        self._by_player = self.base._by_player
        for pid, g in win.groupby("player_id"):
            g = g.sort_values("end_career_match_no")
            ends = g["end_career_match_no"].to_numpy()
            rows = g.index.to_numpy()
            pos = {int(e): i for i, e in enumerate(ends)}
            pid_s = str(pid)
            for i, e in enumerate(ends):
                e = int(e)
                if fixed_delta is not None:
                    tgt = e + fixed_delta
                    if tgt in pos:
                        self.anchors.append((pid_s, e))
                        self._targets.append((np.array([tgt]), np.array([rows[pos[tgt]]])))
                else:
                    avail_d = [d for d in self.deltas if e + int(d) in pos]
                    if not avail_d:
                        continue
                    self.anchors.append((pid_s, e))
                    self._targets.append(
                        (np.array([e + int(d) for d in avail_d]),
                         np.array([rows[pos[e + int(d)]] for d in avail_d])))
        log.info("[%s] anchors=%d (fixed_delta=%s, train deltas=%s)",
                 split, len(self.anchors), fixed_delta,
                 f"{self.deltas[0]}-{self.deltas[-1]}" if fixed_delta is None else "-")

    def __len__(self):
        return len(self.anchors)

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
        pid, e = self.anchors[i]
        ends, _ = self._targets[i]
        if self.fixed_delta is not None:
            d = self.fixed_delta
        else:
            d = int(ends[np.random.randint(len(ends))]) - e
        return self._slice(pid, e), self._slice(pid, e + d), d


def collate_horizon(batch):
    cur = [b[0] for b in batch]
    tgt = [b[1] for b in batch]
    deltas = torch.tensor([b[2] for b in batch], dtype=torch.long)

    def stack(items):
        return {
            "numeric": torch.stack([it["numeric"] for it in items]),
            "nan_mask": torch.stack([it["nan_mask"] for it in items]),
            "surface": torch.stack([it["surface"] for it in items]),
            "tier": torch.stack([it["tier"] for it in items]),
            "pad_mask": torch.stack([it["pad_mask"] for it in items]),
        }
    return stack(cur), stack(tgt), deltas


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


class HorizonPredictor(nn.Module):
    """(state, delta) -> 未来状态。delta 用可学习嵌入（index = (d-10)/5）。"""

    def __init__(self, d: int, hidden: int = 512, d_emb: int = 64,
                 delta_min: int = 10, delta_max: int = 120, blind: bool = False):
        super().__init__()
        self.delta_min = delta_min
        self.blind = blind
        self.emb = nn.Embedding((delta_max - delta_min) // DELTA_STEP + 1, d_emb)
        self.net = nn.Sequential(
            nn.Linear(d + d_emb, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d))

    def forward(self, x, deltas):
        idx = ((deltas - self.delta_min) // DELTA_STEP).clamp(0, self.emb.num_embeddings - 1)
        if self.blind:
            idx = torch.zeros_like(idx)
        return self.net(torch.cat([x, self.emb(idx)], dim=-1))


def pair_loss(pred, target):
    p = F.normalize(pred, dim=-1)
    t = F.normalize(target, dim=-1)
    return F.mse_loss(p, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pretrain_v11.yaml")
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
    blind = not jcfg.get("condition_on_delta", True)
    predictor = HorizonPredictor(cfg["model"]["d_model"], blind=blind).to(device)
    log.info("condition_on_delta: %s", not blind)

    use_mask = cfg.get("tasks", {}).get("mask_recon", {}).get("enabled", False)
    mask_ratio = cfg.get("tasks", {}).get("mask_recon", {}).get("mask_ratio", 0.15)
    mask_w = cfg.get("tasks", {}).get("mask_recon", {}).get("loss_weight", 1.0)
    log.info("horizon JEPA train delta %d-%d | eval %s | mask_recon: %s",
             dmin, dmax, eval_deltas, use_mask)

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
        tr_loss = tr_mask = 0.0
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
                loss = pair_loss(pred, out_t["state"].detach())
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
            tr_loss += float(loss.detach()); nb += 1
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
        va_in = float(np.mean([va[d] for d in eval_deltas if d <= dmax]))  # 训练见过的跨度
        va_out = float(np.mean([va[d] for d in eval_deltas if d > dmax])) if any(
            d > dmax for d in eval_deltas) else float("nan")
        log.info("epoch %d/%d | train %.4f mask %.4f | val(in) %.4f val(out) %.4f | %s | %ds",
                 ep, total_epochs, tr_l, tr_mask / max(nb, 1), va_in, va_out,
                 {d: round(v, 5) for d, v in va.items()}, int(time.time() - t0))
        history.append({"epoch": ep, "train": tr_l, "val_in": va_in,
                        "val_out": va_out, "val_by_delta": {str(d): v for d, v in va.items()}})
        if va_in < best_val:
            best_val = va_in
            cfg_v6 = copy.deepcopy(cfg)
            cfg_v6["model"]["arch"] = "v6"
            torch.save({"model": online.state_dict(), "cfg": cfg_v6,
                        "epoch": ep, "val": {"jepa_in": va_in, "jepa_out": va_out},
                        "target": target.state_dict(),
                        "predictor": predictor.state_dict()},
                       ckpt_path)
    (RESULTS_DIR / "tables" / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history, "best_val": best_val}, indent=1))
    log.info("best val(in): %.5f | checkpoint -> %s", best_val, ckpt_path)


if __name__ == "__main__":
    main()
