"""CareerTraj v3：v2 骨架 + level–style 解耦 + 下一场结局/节奏 pretext。

在 v2（RoPE + time2vec + SDPA）之上新增三个辅助头，全部用窗口内已有信号，无外部标签：
  level_head     : state -> [elo_diff, opp_elo, opp_rank_log1p]（窗口末场，归一化值），
                   显式吸收"水平/对手强度"信息；
  adv_level_head : GRL(state) -> 同目标，反向对抗，促使 style 表征不含水平信息；
  next_head      : token_h[t] -> [won, days_since_prev]（t+1 场，归一化值），
                   结局与节奏 pretext，白送 T1/T10 接口。

下游嵌入仍导出 out["state"]，与 v1/v2 完全兼容；解耦靠训练目标约束。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .model_v2 import CareerTrajModelV2


class GradReverse(torch.autograd.Function):
    """梯度反转层：前向恒等，反向乘以 -lambda。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return -ctx.lam * grad_out, None


def grad_reverse(x: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    return GradReverse.apply(x, lam)


class CareerTrajModelV3(CareerTrajModelV2):
    def __init__(self, *args, level_channels: int = 3, next_channels: int = 2,
                 adv_lambda: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.adv_lambda = adv_lambda
        self.level_head = nn.Sequential(
            nn.LayerNorm(self.d_model), nn.Linear(self.d_model, 128), nn.GELU(),
            nn.Linear(128, level_channels),
        )
        self.adv_level_head = nn.Sequential(
            nn.LayerNorm(self.d_model), nn.Linear(self.d_model, 128), nn.GELU(),
            nn.Linear(128, level_channels),
        )
        self.next_head = nn.Sequential(
            nn.LayerNorm(self.d_model), nn.Linear(self.d_model, next_channels),
        )

    def forward(self, numeric, surface, tier, masked_positions=None) -> dict:
        out = super().forward(numeric, surface, tier, masked_positions)
        state = out["state"]
        out["level_pred"] = self.level_head(state)
        out["adv_level_pred"] = self.adv_level_head(grad_reverse(state, self.adv_lambda))
        out["next_pred"] = self.next_head(out["token_h"])
        return out
