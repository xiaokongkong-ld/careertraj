"""CareerTraj v23：聚合目标双时钟动力学（target-averaged JEPA）。

动机：单场层面有不可约噪声。v22 的异方差 NLL 给了模型"放大方差"的退路，
动力学约束被稀释（T1 全面倒退）。v23 换个思路：不给退路，而是把监督目标
本身做时间聚合——预测未来 K 个窗口的 EMA 目标状态的均值，而不是恰好
Δ 场之后的单个状态。单场噪声在目标里被平均掉，趋势信号保留，
模型仍然被逼着把可预测成分编码进状态。

    目标 = mean_k normalize(E_target(window(e + d − k·s))),  k = 0..K-1
    预测头与 v18 相同：ŝ = s + (Δm/60)·v_m(s) + (Δd/180)·v_d(s)

实现策略与 v18/v22 相同：monkeypatch pretrain_v15 的部件，主循环零改动。
collate 把 K 个目标窗口铺平到 batch 维（B·K），pair loss / NCE 里聚合回 B。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import pretrain_v15
from .pretrain_v18 import (DAY_SCALE, DualClockPairDataset,  # noqa: F401
                           DualClockPredictor, collate_dual)

AGG_K = 4   # 聚合窗口数
AGG_S = 5   # 窗口间隔（场）


class AggDualDataset(DualClockPairDataset):
    """__getitem__ 返回 K 个目标窗口：d-15, d-10, d-5, d（场）。"""

    def __getitem__(self, i: int):
        pid, e = self.anchors[i]
        ends, _ = self._targets[i]
        if self.fixed_delta is not None:
            d = self.fixed_delta
        else:
            d = int(ends[np.random.randint(len(ends))]) - e
        offs = [max(d - k * AGG_S, 5) for k in range(AGG_K - 1, -1, -1)]
        tgts = [self._slice(pid, e + o) for o in offs]
        dd = int((self._date_at(pid, e + d) - self._date_at(pid, e)).days)
        return self._slice(pid, e), tgts, (d, dd)


def _stack(items):
    return {
        "numeric": torch.stack([it["numeric"] for it in items]),
        "nan_mask": torch.stack([it["nan_mask"] for it in items]),
        "surface": torch.stack([it["surface"] for it in items]),
        "tier": torch.stack([it["tier"] for it in items]),
        "pad_mask": torch.stack([it["pad_mask"] for it in items]),
    }


def collate_agg(batch):
    cur = [b[0] for b in batch]
    tgts = [t for b in batch for t in b[1]]  # B*K 个目标窗口
    deltas = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return _stack(cur), _stack(tgts), deltas


def _agg(target: torch.Tensor, bsz: int) -> torch.Tensor:
    """[B*K, D] -> [B, D]：先归一化再平均，再归一化。"""
    if target.size(0) == bsz:
        return target
    t = F.normalize(target, dim=-1).view(bsz, -1, target.size(-1)).mean(1)
    return F.normalize(t, dim=-1)


def pair_loss_agg(pred, target):
    t = _agg(target, pred.size(0))
    return F.mse_loss(F.normalize(pred, dim=-1), t)


_nce_base = pretrain_v15.temporal_nce


def temporal_nce_agg(pred, target, anchor, tau):
    return _nce_base(pred, _agg(target, pred.size(0)), anchor, tau)


pretrain_v15.HorizonPairDataset = AggDualDataset
pretrain_v15.collate_horizon = collate_agg
pretrain_v15.DampedDriftPredictor = DualClockPredictor
pretrain_v15.pair_loss_dyn = pair_loss_agg
pretrain_v15.temporal_nce = temporal_nce_agg

if __name__ == "__main__":
    pretrain_v15.main()
