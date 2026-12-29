"""CareerTraj v4：v2 + 对手身份嵌入（opponent-aware pretraining）。

每个 token 增加对手 ID 嵌入（词表 opp_vocab.json，0=OOV），
与 surface/tier 嵌入并列相加进 token 表示。
其余结构、损失、前向返回与 v2 完全一致；opp=None 时退化为 OOV（向后兼容）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .model_v2 import CareerTrajModelV2


class CareerTrajModelV4(CareerTrajModelV2):
    def __init__(self, *args, n_opp: int = 4096, **kwargs):
        super().__init__(*args, **kwargs)
        self.opp_emb = nn.Embedding(n_opp, self.d_model)
        nn.init.normal_(self.opp_emb.weight, std=0.02)
        with torch.no_grad():
            self.opp_emb.weight[0].zero_()  # OOV 零向量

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
        # 复用 v2 的组装逻辑，仅在 token 表示上加对手嵌入：
        # v2 forward 里 h = num_proj + surface_emb + tier_emb (+ time2vec)，
        # 这里等价地先算 v2 的各部分再注入 opp_emb，最简实现是重写 forward 首段。
        B, L, _ = numeric.shape
        x = numeric
        if masked_positions is not None:
            mask_vec = self.mask_token.to(x.dtype).view(1, 1, -1).expand_as(x)
            x = torch.where(masked_positions.unsqueeze(-1), mask_vec, x)
        h = (self.num_proj(x) + self.surface_emb(surface) + self.tier_emb(tier)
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
            "proj": torch.nn.functional.normalize(self.proj_head(state), dim=-1),
        }
