"""CareerTraj v24：多粒度动力学头（multi-granularity dynamics heads）。

动机：v18（单窗口目标）头部锋利但整体噪声大；v23（聚合目标）整体稳但头部变钝。
两种粒度各自携带真实且可分离的信息。v24 把 128 维动态子空间切成
4 组 × 32 维，每组一个独立的双时钟速度头，分管不同尺度：
    头0（dims 0-31） ：细粒度，Δm ∈ [10,20]，单窗口目标
    头1（dims 32-63）：中程，  Δm ∈ [20,40]，单窗口目标
    头2（dims 64-95）：长程，  Δm ∈ [40,60]，聚合目标（4 窗口均值，v23 式）
    头3（dims 96-127）：全局， Δm ∈ [10,60]，单窗口目标（保留 v18 行为）
每个训练样本随机采一个尺度 r 训练对应头（头3 始终训练），
损失按尺度掩码到对应维度组，组内做归一化 MSE（与 v15 同式）。

实现策略与 v18/v22/v23 相同：monkeypatch pretrain_v15，主循环零改动。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pretrain_v15
from .pretrain_v18 import DAY_SCALE, DualClockPairDataset
from .pretrain_v15 import DYN_DIM

G = 4                      # 头数
GD = DYN_DIM // G          # 每头 32 维
AGG_K = 4                  # 长程头聚合窗口数
AGG_S = 5                  # 聚合窗口间隔（场）
RANGES = [(10, 20), (20, 40), (40, 60), (10, 60)]  # 各头 Δm 范围

_PREDICTOR_REF: dict = {}


def _regime_of(d: int) -> int:
    return 0 if d <= 20 else (1 if d <= 40 else 2)


class MultiGranDataset(DualClockPairDataset):
    """__getitem__ 返回 4 个目标窗口（单窗口尺度时 4 个相同）+ (d, dd, regime)。"""

    def __getitem__(self, i: int):
        pid, e = self.anchors[i]
        ends, _ = self._targets[i]
        if self.fixed_delta is not None:
            d = self.fixed_delta
            r = _regime_of(d)
        else:
            r = int(np.random.randint(3))
            lo, hi = RANGES[r]
            cand = [x for x in ends if lo <= x - e <= hi]
            if not cand:  # 该锚点历史不足，退回全局范围
                r = 2
                cand = [x for x in ends if x - e >= 10]
            d = int(cand[np.random.randint(len(cand))]) - e
        dd = int((self._date_at(pid, e + d) - self._date_at(pid, e)).days)
        if r == 2:
            offs = [max(d - k * AGG_S, 5) for k in range(AGG_K - 1, -1, -1)]
        else:
            offs = [d] * AGG_K
        tgts = [self._slice(pid, e + o) for o in offs]
        return self._slice(pid, e), tgts, (d, dd, r)


def _stack(items):
    return {
        "numeric": torch.stack([it["numeric"] for it in items]),
        "nan_mask": torch.stack([it["nan_mask"] for it in items]),
        "surface": torch.stack([it["surface"] for it in items]),
        "tier": torch.stack([it["tier"] for it in items]),
        "pad_mask": torch.stack([it["pad_mask"] for it in items]),
    }


def collate_mgran(batch):
    cur = [b[0] for b in batch]
    tgts = [t for b in batch for t in b[1]]
    deltas = torch.tensor([b[2] for b in batch], dtype=torch.long)  # [B,3]
    return _stack(cur), _stack(tgts), deltas


class MultiGranPredictor(nn.Module):
    """4 组独立双时钟速度头：out_g = x_g + Δm̃·vm_g(x_g) + Δd̃·vd_g(x_g)。"""

    def __init__(self, d: int = DYN_DIM, hidden: int = 256):
        super().__init__()
        def head():
            return nn.Sequential(
                nn.Linear(GD, hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.GELU(),
                nn.Linear(hidden, GD))
        self.vm = nn.ModuleList([head() for _ in range(G)])
        self.vd = nn.ModuleList([head() for _ in range(G)])
        self.log_gamma = nn.Parameter(torch.zeros(1))  # 兼容训练日志
        _PREDICTOR_REF["m"] = self

    def forward(self, x, deltas):
        dm = deltas[:, 0].float().unsqueeze(-1) / pretrain_v15.DELTA_SCALE
        dd = deltas[:, 1].float().unsqueeze(-1) / DAY_SCALE
        self._last_regime = deltas[:, 2]
        outs = []
        for g in range(G):
            xg = x[:, g * GD:(g + 1) * GD]
            outs.append(xg + dm * self.vm[g](xg) + dd * self.vd[g](xg))
        return torch.cat(outs, dim=-1)


def _agg_targets(target: torch.Tensor, bsz: int) -> torch.Tensor:
    """[B*K, D] -> [B, D]：组内归一化后平均（相同窗口等于自身）。"""
    if target.size(0) == bsz:
        return target
    t = F.normalize(target, dim=-1).view(bsz, -1, target.size(-1)).mean(1)
    return F.normalize(t, dim=-1)


def pair_loss_mgran(pred, target):
    """按尺度掩码的组内归一化 MSE：样本只监督其尺度对应的头（头3 恒监督）。"""
    B = pred.size(0)
    t = _agg_targets(target, B)
    reg = _PREDICTOR_REF["m"]._last_regime
    losses = []
    for g in range(G):
        sl = slice(g * GD, (g + 1) * GD)
        if g < G - 1:
            m = reg == g
            if not m.any():
                continue
        else:
            m = torch.ones(B, dtype=torch.bool, device=pred.device)
        p = F.normalize(pred[m, sl], dim=-1)
        tg = F.normalize(t[m, sl], dim=-1)
        losses.append(F.mse_loss(p, tg))
    return torch.stack(losses).mean()


_nce_base = pretrain_v15.temporal_nce


def temporal_nce_mgran(pred, target, anchor, tau):
    return _nce_base(pred, _agg_targets(target, pred.size(0)), anchor, tau)


pretrain_v15.HorizonPairDataset = MultiGranDataset
pretrain_v15.collate_horizon = collate_mgran
pretrain_v15.DampedDriftPredictor = MultiGranPredictor
pretrain_v15.pair_loss_dyn = pair_loss_mgran
pretrain_v15.temporal_nce = temporal_nce_mgran

if __name__ == "__main__":
    pretrain_v15.main()
