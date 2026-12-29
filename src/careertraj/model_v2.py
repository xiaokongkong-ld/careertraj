"""CareerTraj v2 主力基座：RoPE + time2vec + SDPA(FlashAttention) 的自定义 Transformer。

与 v1 的差异：
- 位置编码：可学习绝对位置 -> RoPE 旋转位置编码（对序列外推更稳）；
- 时间编码：days_since_prev 除数值通道外，额外过 time2vec 周期性编码加入 token 嵌入
  （比赛间隔高度不规则，等距正弦位置编码无法表达"休赛 200 天"这种语义）；
- 注意力：F.scaled_dot_product_attention，CUDA 上自动走 FlashAttention；
- 前向接口与 v1 完全一致（forward 返回 dict），pretrain 按 config 切换。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rope_angles(seq_len: int, dim: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, D/2]
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, L, D]；cos/sin: [L, D/2]。"""
    x1, x2 = x.chunk(2, dim=-1)
    c = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, L, D/2]
    s = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class Time2Vec(nn.Module):
    """time2vec：1 个线性项 + k 个正弦周期项，捕获休赛季/背靠背等多尺度节奏。"""

    def __init__(self, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.periodic = nn.Linear(1, out_dim - 1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:  # t: [B, L, 1]
        return torch.cat([self.linear(t), torch.sin(self.periodic(t))], dim=-1)


class Block(nn.Module):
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

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, D // self.n_heads).transpose(1, 2)
        k = k.view(B, L, self.n_heads, D // self.n_heads).transpose(1, 2)
        v = v.view(B, L, self.n_heads, D // self.n_heads).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        o = o.transpose(1, 2).reshape(B, L, D)
        x = x + self.drop(self.attn_out(o))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class CareerTrajModelV2(nn.Module):
    """与 v1 相同的构造/前向签名，外加 days_idx（days_since_prev 在数值通道中的下标）。"""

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
            [Block(d_model, n_heads, dim_ff, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.recon_head = nn.Linear(d_model, n_numeric)
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, proj_dim)
        )

    def forward(
        self,
        numeric: torch.Tensor,
        surface: torch.Tensor,
        tier: torch.Tensor,
        masked_positions: torch.Tensor | None = None,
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
