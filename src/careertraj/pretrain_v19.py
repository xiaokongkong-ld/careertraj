"""CareerTraj v19：可学习低秩动态子空间 + 双时钟一阶动力学。

v15/v18 把动态子空间硬编码为 state 的后 128 维。v19 让模型自己学：
    z = P s,  P ∈ R^{r×512},  PP^T ≈ I_r
    ẑ = z + (Δm/60)·u_m(z) + (Δd/180)·u_d(z)
    ŝ = s + P^T (ẑ - z)   （隐含形式，损失直接在 z 空间计算）
正交约束 L_orth = ||P P^T - I_r||_F^2 保证子空间不塌缩、不冗余。

实现策略与 v18 相同：monkeypatch pretrain_v15，主循环零改动。
DYN_DIM 改为 512（动力学读全状态），pair/NCE 损失内部投影到 z 空间。
ckpt 仍存完整 512d 在线编码器，下游零改动兼容。

环境变量：
  CAREERTRAJ_LOWRANK_R  子空间维数（默认 64）
  CAREERTRAJ_ORTH_W     正交约束权重（默认 0.1）
"""
from __future__ import annotations

import logging
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pretrain_v15
from .pretrain_v18 import DAY_SCALE, DualClockPairDataset, collate_dual

log = logging.getLogger(__name__)

R = int(os.environ.get("CAREERTRAJ_LOWRANK_R", "64"))
ORTH_W = float(os.environ.get("CAREERTRAJ_ORTH_W", "0.1"))
DUAL = os.environ.get("CAREERTRAJ_DUALCLOCK", "1") == "1"  # 0 = 单时钟消融臂
D_FULL = 512

_ACTIVE = None  # 当前 predictor 实例（单例），供损失函数取 P


class LowRankDualClockPredictor(nn.Module):
    """z = P s ；ẑ = z + (Δm/60)·u_m(z) + (Δd/180)·u_d(z)。返回 ẑ。"""

    def __init__(self, d: int = D_FULL, hidden: int = 256, r: int = R):
        super().__init__()
        global _ACTIVE
        self.r = r
        self.proj = nn.Parameter(torch.empty(r, d))
        nn.init.orthogonal_(self.proj)
        self.um = nn.Sequential(
            nn.Linear(r, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, r))
        self.ud = nn.Sequential(
            nn.Linear(r, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, r))
        self.log_gamma = nn.Parameter(torch.zeros(1))  # 兼容训练日志
        _ACTIVE = self
        log.info("v19 low-rank subspace r=%d | orth_w=%.3f | %s",
                 r, ORTH_W, "dual-clock" if DUAL else "single-clock (ablation)")

    def orth_penalty(self):
        g = self.proj @ self.proj.T
        eye = torch.eye(self.r, device=g.device, dtype=g.dtype)
        return (g - eye).norm(p="fro") ** 2

    def forward(self, x, deltas):
        z = x @ self.proj.T                                   # [B, r]
        dm = deltas[:, 0].float().unsqueeze(-1) / pretrain_v15.DELTA_SCALE
        out = z + dm * self.um(z)
        if DUAL:
            dd = deltas[:, 1].float().unsqueeze(-1) / DAY_SCALE
            out = out + dd * self.ud(z)
        return out


def _to_z(x):
    """512d 状态投影到 z 空间；若已是 r 维则原样返回。"""
    if x.shape[-1] == _ACTIVE.r:
        return x
    return x @ _ACTIVE.proj.T


def pair_loss_lowrank(pred, target):
    p = F.normalize(pred, dim=-1)
    t = F.normalize(_to_z(target), dim=-1)
    base = F.mse_loss(p, t)
    if pred.requires_grad:
        return base + ORTH_W * _ACTIVE.orth_penalty()
    return base


def temporal_nce_lowrank(pred, pos_state, neg_state, tau: float):
    p = F.normalize(pred, dim=-1)
    pos = (p * F.normalize(_to_z(pos_state), dim=-1)).sum(-1)
    neg = (p * F.normalize(_to_z(neg_state), dim=-1)).sum(-1)
    return F.softplus((neg - pos) / tau).mean()


pretrain_v15.HorizonPairDataset = DualClockPairDataset
pretrain_v15.collate_horizon = collate_dual
pretrain_v15.DYN_DIM = D_FULL          # 主循环切片 [:, -512:] 即全状态
pretrain_v15.DampedDriftPredictor = LowRankDualClockPredictor
pretrain_v15.pair_loss_dyn = pair_loss_lowrank
pretrain_v15.temporal_nce = temporal_nce_lowrank

if __name__ == "__main__":
    pretrain_v15.main()
