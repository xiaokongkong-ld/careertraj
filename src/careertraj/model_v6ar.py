"""v6 的 GPT 式自回归变体：CLS 移到序列末尾 + 因果注意力。

state = 末尾 CLS 位置（因果注意力下它看到了完整窗口）。
recon 头输出位置 t 的向量被训练为预测第 t+1 场的 numeric 特征。
参数名与 CareerTrajModelV6 完全一致，checkpoint 可直接被 build_model 加载。
"""
from __future__ import annotations

import torch

from .model_v6 import CareerTrajModelV6, _rope_angles


class CareerTrajModelV6AR(CareerTrajModelV6):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 掩码重建专用头（因果注意力下只用过去重建），与 AR 的 recon 头分开
        self.mask_head = torch.nn.Linear(self.d_model, self.recon_head.out_features)

    def _attn_bias(self, L_full: int, pad_mask: torch.Tensor | None,
                   device, dtype) -> torch.Tensor:
        i = torch.arange(L_full, device=device).view(-1, 1)
        j = torch.arange(L_full, device=device).view(1, -1)
        bias = torch.zeros(1, 1, L_full, L_full, device=device, dtype=dtype)
        bias = bias.masked_fill((j > i).view(1, 1, L_full, L_full),
                                float("-inf"))
        if pad_mask is not None:
            B = pad_mask.shape[0]
            key_pad = torch.cat(
                [pad_mask, torch.zeros(B, 1, dtype=torch.bool, device=device)],
                dim=1)  # CLS 在末尾，永不屏蔽
            bias = bias.expand(B, -1, -1, -1).masked_fill(
                key_pad.view(B, 1, 1, L_full), float("-inf"))
        return bias

    def forward(self, numeric, surface, tier, masked_positions=None,
                pad_mask=None) -> dict:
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
        h = torch.cat([h, cls], dim=1)  # CLS 在末尾
        h = self.emb_norm(self.emb_dropout(h))
        cos, sin = _rope_angles(h.size(1), self.d_model // self.n_heads,
                                h.device, h.dtype)
        attn_bias = self._attn_bias(h.size(1), pad_mask, h.device, h.dtype)
        for blk in self.blocks:
            h = blk(h, cos, sin, attn_bias)
        h = self.final_norm(h)
        state = h[:, -1]
        return {
            "state": state,
            "token_h": h[:, :-1],
            "recon": self.recon_head(h[:, :-1]),
            "maskrecon": self.mask_head(h[:, :-1]),
            "proj": torch.nn.functional.normalize(self.proj_head(state), dim=-1),
        }
