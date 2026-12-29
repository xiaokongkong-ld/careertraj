"""CareerTraj v22：异方差双时钟动力学（heteroscedastic JEPA）。

动机：单场胜负有不可约噪声（抢七、伤病、当天状态）。v18 的确定性预测头
只能把噪声硬塞进状态均值；v22 让预测头同时输出未来状态的不确定度，
用高斯 NLL 训练：
    ŝ = s + (Δm/60)·v_m(s) + (Δd/180)·v_d(s)
    log σ²(s) 由独立头预测，且随视界线性放大（布朗运动式）：
    Var = exp(logvar(s)) · h,  h = (Δm̃ + Δd̃)/2
损失 = 0.5·Σ_i [ (p_i − t_i)²/σ_i² + log σ_i² ]，p/t 为 L2 归一化后的向量。
可预测的趋势进均值，不可预测的随机性进方差——噪声与信号解耦。

实现策略与 v18 相同：monkeypatch pretrain_v15 的三个部件 + pair_loss_dyn，
主训练循环零改动。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pretrain_v15
from .pretrain_v18 import DualClockPairDataset, collate_dual, DAY_SCALE
from .pretrain_v15 import DYN_DIM

_PREDICTOR_REF: dict = {}


class HeteroDualClockPredictor(nn.Module):
    """ŝ = s + (Δm/60)·v_m(s) + (Δd/180)·v_d(s)，并输出随视界放大的方差。"""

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
        self.logvar = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, d))
        self.log_gamma = nn.Parameter(torch.zeros(1))  # 兼容训练日志
        _PREDICTOR_REF["m"] = self

    def forward(self, x, deltas):
        dm = deltas[:, 0].float().unsqueeze(-1) / pretrain_v15.DELTA_SCALE
        dd = deltas[:, 1].float().unsqueeze(-1) / DAY_SCALE
        out = x + dm * self.vm(x) + dd * self.vd(x)
        # 视界 h：最短 Δm=10 → h≈0.08；方差随视界线性放大
        h = ((dm + dd) / 2).clamp(min=0.05)
        lv = self.logvar(x).clamp(-8.0, 8.0)
        self._last_var = torch.exp(lv) * h
        return out


def pair_loss_het(pred, target):
    """归一化空间的高斯 NLL：0.5·Σ[(p−t)²/σ² + log σ²]。"""
    p = F.normalize(pred, dim=-1)
    t = F.normalize(target, dim=-1)
    var = _PREDICTOR_REF["m"]._last_var
    nll = 0.5 * ((p - t) ** 2 / var + torch.log(var))
    return nll.sum(-1).mean()


pretrain_v15.HorizonPairDataset = DualClockPairDataset
pretrain_v15.collate_horizon = collate_dual
pretrain_v15.DampedDriftPredictor = HeteroDualClockPredictor
pretrain_v15.pair_loss_dyn = pair_loss_het

if __name__ == "__main__":
    pretrain_v15.main()
