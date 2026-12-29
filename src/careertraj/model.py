"""CareerTraj 序列模型（规格书 §3.2）。

输入：逐场 token（数值向量 MLP 嵌入 + 场地/级别 embedding + 时间差经 days_since_prev
数值通道输入）；[CLS] 池化得 256 维 state embedding。
任务头：masked match 数值回归头 + 对比学习投影头。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CareerTrajModel(nn.Module):
    def __init__(
        self,
        n_numeric: int,
        n_surface: int,
        n_tier: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        dim_ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 512,
        proj_dim: int = 128,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_numeric = n_numeric

        self.num_proj = nn.Sequential(
            nn.Linear(n_numeric, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.surface_emb = nn.Embedding(n_surface, d_model)
        self.tier_emb = nn.Embedding(n_tier, d_model)
        self.mask_token = nn.Parameter(torch.randn(n_numeric) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len + 1, d_model) * 0.02)
        self.emb_dropout = nn.Dropout(dropout)
        self.emb_norm = nn.LayerNorm(d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

        self.recon_head = nn.Linear(d_model, n_numeric)
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, proj_dim)
        )

    def embed_tokens(
        self,
        numeric: torch.Tensor,      # [B, L, C]（mask 后的输入）
        surface: torch.Tensor,      # [B, L]
        tier: torch.Tensor,         # [B, L]
    ) -> torch.Tensor:
        h = self.num_proj(numeric) + self.surface_emb(surface) + self.tier_emb(tier)
        return h

    def forward(
        self,
        numeric: torch.Tensor,
        surface: torch.Tensor,
        tier: torch.Tensor,
        masked_positions: torch.Tensor | None = None,  # [B, L] bool，被 mask 的 token
    ) -> dict:
        B = numeric.size(0)
        x = numeric
        if masked_positions is not None:
            mask_vec = self.mask_token.to(x.dtype).view(1, 1, -1).expand_as(x)
            x = torch.where(masked_positions.unsqueeze(-1), mask_vec, x)
        h = self.embed_tokens(x, surface, tier)
        cls = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, h], dim=1)  # [B, L+1, D]
        h = self.emb_norm(self.emb_dropout(h + self.pos_emb[:, : h.size(1)]))
        h = self.encoder(h)
        state = h[:, 0]                 # [CLS]
        return {
            "state": state,                                   # [B, D]
            "token_h": h[:, 1:],                              # [B, L, D]
            "recon": self.recon_head(h[:, 1:]),               # [B, L, C]
            "proj": F.normalize(self.proj_head(state), dim=-1),  # [B, P]
        }


def masked_recon_loss(
    recon: torch.Tensor,        # [B, L, C]
    target: torch.Tensor,       # [B, L, C]
    masked_positions: torch.Tensor,  # [B, L] bool
    nan_mask: torch.Tensor,     # [B, L, C] bool，原始缺失
) -> torch.Tensor:
    """只在被 mask 且原始非缺失的位置上计算 Smooth L1。"""
    valid = masked_positions.unsqueeze(-1) & ~nan_mask
    if valid.sum() == 0:
        return recon.new_zeros(())
    loss = F.smooth_l1_loss(recon, target, reduction="none")
    return (loss * valid).sum() / valid.sum().clamp(min=1)


def multi_positive_infonce(
    proj: torch.Tensor,      # [B, P] 已 L2 归一化
    labels: torch.Tensor,    # [B] 簇标签，-1 = 无标签
    tau: float = 0.1,
) -> torch.Tensor:
    """同簇为正样本的 multi-positive InfoNCE（supcon 风格）。"""
    sim = proj @ proj.T / tau                      # [B, B]
    B = proj.size(0)
    eye = torch.eye(B, dtype=torch.bool, device=proj.device)
    pos = (labels.view(-1, 1) == labels.view(1, -1)) & ~eye & (labels.view(-1, 1) >= 0)
    # 分母排除自身：exp(self) 置 0 而非把 logits 置 -inf（否则 -inf*0 产生 NaN）
    exp_sim = torch.exp(sim) * (~eye)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-12))
    n_pos = pos.sum(dim=1)
    valid_anchor = n_pos > 0
    if valid_anchor.sum() == 0:
        return proj.new_zeros(())
    loss = -(log_prob * pos).sum(dim=1) / n_pos.clamp(min=1)
    return loss[valid_anchor].mean()
