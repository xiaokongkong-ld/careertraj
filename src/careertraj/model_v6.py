"""CareerTraj v6：累积 + 可学习recency衰减的长窗口基座。

与 v2 的差异（其余完全一致）：
- 变长窗口（默认 60 场，生涯早期左 padding），state 语义从"最近 20 场"变为
  "生涯至今的全部比赛，按学习到的衰减少量加权"——真正的累积型状态；
- 每个注意力头一个可学习的 recency 衰减率 lambda_h = softplus(theta_h)，
  对 key 位置 j（比赛 token）在注意力 logit 上加 -lambda_h * dist(j)，
  dist = 距窗口末场的场次数；CLS 位不衰减。初始化半衰期 ~15 场
  （theta 使 softplus ≈ ln2/15），多头可分化出短/长期头；
- 前向新增可选 pad_mask [B, L]（True=左 padding 位），注意力屏蔽且
  重建 loss 由调用方用 nan_mask 排除（dataset 已在 pad 位置置 nan_mask=True）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v2 import Time2Vec, _rope_angles, apply_rope


class BlockV6(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_ff, d_model)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, attn_bias=None):
        B, L, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, D // self.n_heads).transpose(1, 2)
        k = k.view(B, L, self.n_heads, D // self.n_heads).transpose(1, 2)
        v = v.view(B, L, self.n_heads, D // self.n_heads).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0,
            attn_mask=attn_bias,
        )
        o = o.transpose(1, 2).reshape(B, L, D)
        x = x + self.drop(self.attn_out(o))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class CareerTrajModelV6(nn.Module):
    """构造/前向签名与 v2 一致，外加 days_idx 与可选 pad_mask。"""

    def __init__(
        self,
        n_numeric: int,
        n_surface: int,
        n_tier: int,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        dim_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 512,
        proj_dim: int = 128,
        days_idx: int = -1,
        init_half_life: float = 15.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.days_idx = days_idx

        self.num_proj = nn.Sequential(
            nn.Linear(n_numeric, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.surface_emb = nn.Embedding(n_surface, d_model)
        self.tier_emb = nn.Embedding(n_tier, d_model)
        self.time2vec = Time2Vec(d_model)
        self.mask_token = nn.Parameter(torch.randn(n_numeric) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.emb_dropout = nn.Dropout(dropout)
        self.emb_norm = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList(
            [BlockV6(d_model, n_heads, dim_ff, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.recon_head = nn.Linear(d_model, n_numeric)
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, proj_dim)
        )
        # 每头 recency 衰减：lambda = softplus(theta)，init 使半衰期 = init_half_life 场
        import math
        lam0 = math.log(2.0) / max(init_half_life, 1.0)
        # softplus 逆：theta = log(exp(lam)-1)
        theta0 = math.log(math.expm1(lam0))
        self.decay_theta = nn.Parameter(torch.full((n_heads,), theta0))

    def _attn_bias(self, L_full: int, pad_mask: torch.Tensor | None,
                   device, dtype) -> torch.Tensor | None:
        """key 位置加性偏置 [1|B, H, 1, L_full]；CLS（j=0）不衰减。"""
        lam = F.softplus(self.decay_theta).to(dtype)  # [H]
        dist = torch.arange(L_full - 1, -1, -1, device=device, dtype=dtype)  # [L_full]
        dist[0] = 0.0  # CLS
        bias = -lam.view(1, -1, 1, 1) * dist.view(1, 1, 1, L_full)  # [1,H,1,L]
        if pad_mask is not None:
            B = pad_mask.shape[0]
            key_pad = torch.cat(
                [torch.zeros(B, 1, dtype=torch.bool, device=device), pad_mask], dim=1)
            bias = bias.expand(B, -1, -1, -1).masked_fill(
                key_pad.view(B, 1, 1, L_full), float("-inf"))
        return bias

    def forward(
        self,
        numeric: torch.Tensor,
        surface: torch.Tensor,
        tier: torch.Tensor,
        masked_positions: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> dict:
        B, L, _ = numeric.shape
        x = numeric
        if masked_positions is not None:
            mask_vec = self.mask_token.to(x.dtype).view(1, 1, -1).expand_as(x)
            x = torch.where(masked_positions.unsqueeze(-1), mask_vec, x)
        h = self.num_proj(x) + self.surface_emb(surface) + self.tier_emb(tier)
        if self.days_idx >= 0:
            t = numeric[:, :, self.days_idx : self.days_idx + 1]
            h = h + self.time2vec(t.to(h.dtype))
        cls = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, h], dim=1)
        h = self.emb_norm(self.emb_dropout(h))
        cos, sin = _rope_angles(h.size(1), self.d_model // self.n_heads, h.device, h.dtype)
        attn_bias = self._attn_bias(h.size(1), pad_mask, h.device, h.dtype)
        for blk in self.blocks:
            h = blk(h, cos, sin, attn_bias)
        h = self.final_norm(h)
        state = h[:, 0]
        return {
            "state": state,
            "token_h": h[:, 1:],
            "recon": self.recon_head(h[:, 1:]),
            "proj": F.normalize(self.proj_head(state), dim=-1),
        }
