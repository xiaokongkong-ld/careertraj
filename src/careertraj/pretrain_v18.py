"""CareerTraj v18：双时钟一阶动力学（比赛时钟 + 日历时钟）。

动机：同样相隔 Δm 场，一名球员可能只用六周，另一名可能因伤经历一年。
单一时钟把两种演化强行平均。v18 让动力学头输出两个速度场：
    ŝ = s + (Δm/60)·v_m(s) + (Δd/180)·v_d(s)
Δm = 未来场数，Δd = 实际天数；v_m 捕捉参赛带来的状态变化，
v_d 捕捉时间流逝带来的恢复/伤病/老化/生疏效应。

实现策略与 v17 相同：monkeypatch pretrain_v15 的三个部件，
主训练循环零改动。deltas 张量变为 [B, 2]（[:,0]=场数, [:1]=天数）。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import pretrain_v15
from .pretrain_v11 import HorizonPairDataset, collate_horizon as _collate_base
from .pretrain_v15 import DYN_DIM

DAY_SCALE = 180.0

import os
DUAL = os.environ.get("CAREERTRAJ_DUALCLOCK", "1") == "1"  # 0 = 单时钟消融臂


class DualClockPairDataset(HorizonPairDataset):
    """__getitem__ 额外返回日历天数差 dd。"""

    def _date_at(self, pid: str, end: int):
        g = self._by_player[pid]
        return g.loc[:end]["date"].iloc[-1]

    def __getitem__(self, i: int):
        pid, e = self.anchors[i]
        ends, _ = self._targets[i]
        if self.fixed_delta is not None:
            d = self.fixed_delta
        else:
            d = int(ends[np.random.randint(len(ends))]) - e
        dd = int((self._date_at(pid, e + d) - self._date_at(pid, e)).days)
        return self._slice(pid, e), self._slice(pid, e + d), (d, dd)


def collate_dual(batch):
    cur = [b[0] for b in batch]
    tgt = [b[1] for b in batch]
    deltas = torch.tensor([b[2] for b in batch], dtype=torch.long)  # [B, 2]

    def stack(items):
        return {
            "numeric": torch.stack([it["numeric"] for it in items]),
            "nan_mask": torch.stack([it["nan_mask"] for it in items]),
            "surface": torch.stack([it["surface"] for it in items]),
            "tier": torch.stack([it["tier"] for it in items]),
            "pad_mask": torch.stack([it["pad_mask"] for it in items]),
        }

    return stack(cur), stack(tgt), deltas


class DualClockPredictor(nn.Module):
    """ŝ = s + (Δm/60)·v_m(s) + (Δd/180)·v_d(s)。"""

    def __init__(self, d: int = DYN_DIM, hidden: int = 256):
        super().__init__()
        self.vm = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d))
        self.vd = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d))
        self.log_gamma = nn.Parameter(torch.zeros(1))  # 兼容训练日志

    def forward(self, x, deltas):
        dm = deltas[:, 0].float().unsqueeze(-1) / pretrain_v15.DELTA_SCALE
        out = x + dm * self.vm(x)
        if DUAL:
            dd = deltas[:, 1].float().unsqueeze(-1) / DAY_SCALE
            out = out + dd * self.vd(x)
        return out


pretrain_v15.HorizonPairDataset = DualClockPairDataset
pretrain_v15.collate_horizon = collate_dual
pretrain_v15.DampedDriftPredictor = DualClockPredictor

if __name__ == "__main__":
    pretrain_v15.main()
