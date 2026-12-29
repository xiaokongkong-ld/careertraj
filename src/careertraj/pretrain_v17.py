"""CareerTraj v17：一阶速度臂（四臂决胜对照之一）。

与 v15（阻尼二阶）唯一差异：预测器只输出速度场 v，不含加速度项——
    s(t+Δ) = s(t) + Δ̃·v,   Δ̃ = Δ/60
这是审稿人点名的关键对照：一阶趋势本身不会出现无阻尼二次项的远端膨胀，
若阻尼二阶相对一阶仍有远期增益，才能证明二阶结构的独立价值。

复用 v15 全部训练配方（EMA、NCE、动静子空间、mask 重建）。
"""
from __future__ import annotations

import copy

import torch.nn as nn

from . import pretrain_v15
from .pretrain_v15 import DYN_DIM


class FirstOrderPredictor(nn.Module):
    """s_dyn(t+Δ) = s_dyn + Δ̃·v。"""

    def __init__(self, d: int = DYN_DIM, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d))
        self.log_gamma = nn.Parameter(__import__("torch").zeros(1))  # 兼容日志

    def forward(self, x, deltas):
        v = self.net(x)
        dn = deltas.float().unsqueeze(-1) / pretrain_v15.DELTA_SCALE
        return x + dn * v


pretrain_v15.DampedDriftPredictor = FirstOrderPredictor

if __name__ == "__main__":
    pretrain_v15.main()
