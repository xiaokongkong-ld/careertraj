"""CareerTraj v5：v4 + PLR 数值特征嵌入（Gorishniy et al., NeurIPS 2022）。

动机：树模型在数值特征上的分段常数归纳偏置是其胜过 NN 的主因之一；
PLR（Periodic-Linear-ReLU）为每个数值特征学习一组周期基函数，
让 Transformer 对数值的"分箱/阈值"结构具有同等表达能力，
是 tabular DL 反超树模型被重复验证的最大单点改进。

每个标量 x_i：z_i = W2 · ReLU(W1 · [sin(2π f x_i), cos(2π f x_i)])
（f 为可学习频率，N(0, sigma) 初始化），拼接全部特征后线性投影到 d_model。
其余结构、损失、前向返回与 v4 完全一致。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v4 import CareerTrajModelV4


class CareerTrajModelV5(CareerTrajModelV4):
    def __init__(self, *args, plr_k: int = 24, plr_m: int = 16,
                 plr_sigma: float = 0.1, **kwargs):
        n_numeric = kwargs.get("n_numeric", args[0] if args else None)
        super().__init__(*args, **kwargs)
        C, D = n_numeric, self.d_model
        self.plr_k, self.plr_m = plr_k, plr_m
        self.plr_freq = nn.Parameter(torch.randn(C, plr_k) * plr_sigma)
        self.plr_w1 = nn.Parameter(torch.randn(C, 2 * plr_k, plr_m) / math.sqrt(2 * plr_k))
        self.plr_b1 = nn.Parameter(torch.zeros(C, plr_m))
        self.plr_w2 = nn.Parameter(torch.randn(C, plr_m, plr_m) / math.sqrt(plr_m))
        self.plr_b2 = nn.Parameter(torch.zeros(C, plr_m))
        self.plr_out = nn.Linear(C * plr_m, D)

    def plr_embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, C] -> [B, L, D]"""
        z = x.unsqueeze(-1) * self.plr_freq.to(x.dtype)        # [B, L, C, k]
        z = torch.cat([torch.sin(2 * math.pi * z), torch.cos(2 * math.pi * z)], dim=-1)
        h = torch.einsum("blck,ckm->blcm", z, self.plr_w1) + self.plr_b1
        h = F.relu(h)
        h = torch.einsum("blcm,cmn->blcn", h, self.plr_w2) + self.plr_b2
        return self.plr_out(h.flatten(-2))

    def forward(
        self,
        numeric: torch.Tensor,
        surface: torch.Tensor,
        tier: torch.Tensor,
        masked_positions: torch.Tensor | None = None,
        opp: torch.Tensor | None = None,
    ) -> dict:
        if opp is None:
            opp = torch.zeros_like(surface)
        B, L, _ = numeric.shape
        x = numeric
        if masked_positions is not None:
            mask_vec = self.mask_token.to(x.dtype).view(1, 1, -1).expand_as(x)
            x = torch.where(masked_positions.unsqueeze(-1), mask_vec, x)
        h = (self.plr_embed(x) + self.surface_emb(surface) + self.tier_emb(tier)
             + self.opp_emb(opp))
        if self.days_idx >= 0:
            t = numeric[:, :, self.days_idx: self.days_idx + 1]
            h = h + self.time2vec(t.to(h.dtype))
        cls = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, h], dim=1)
        h = self.emb_norm(self.emb_dropout(h))
        from .model_v2 import _rope_angles
        cos, sin = _rope_angles(h.size(1), self.d_model // self.n_heads,
                                h.device, h.dtype)
        for blk in self.blocks:
            h = blk(h, cos, sin)
        h = self.final_norm(h)
        state = h[:, 0]
        return {
            "state": state,
            "token_h": h[:, 1:],
            "recon": self.recon_head(h[:, 1:]),
            "proj": F.normalize(self.proj_head(state), dim=-1),
        }
