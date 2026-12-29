"""消融臂：去掉 kNN-gated 注意力的每头 recency 衰减（其余与 v18 双时钟一致）。

做法与 pretrain_v18 相同：monkeypatch 后复用 pretrain_v15 主循环。
_attn_bias 中保留 padding 掩码，去掉 -λ·dist 的场次距离衰减项。
"""
from __future__ import annotations

import torch

from . import model_v6, pretrain_v15, pretrain_v18  # noqa: F401


def _attn_bias_noattn(self, L_full, pad_mask, device, dtype):
    if pad_mask is None:
        return None
    B = pad_mask.shape[0]
    key_pad = torch.cat(
        [torch.zeros(B, 1, dtype=torch.bool, device=device), pad_mask], dim=1)
    bias = torch.zeros(B, 1, 1, L_full, device=device, dtype=dtype)
    return bias.masked_fill(key_pad.view(B, 1, 1, L_full), float("-inf"))


model_v6.CareerTrajModelV6._attn_bias = _attn_bias_noattn

if __name__ == "__main__":
    pretrain_v15.main()
