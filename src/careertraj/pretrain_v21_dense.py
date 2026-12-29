"""v21-dense：主模型的加密监督臂。

两处改动（其余与 v18 双时钟完全一致）：
1. 预训练窗口锚点步长 5 → 3（窗口数 63.5k → 105.9k），
   通过环境变量指向 state_windows_v2_le2021_s3.parquet；
2. 动力学头跨度采样 DELTA_STEP 5 → 3，delta_min 10 → 3，
   获得更接近 AR 的近未来稠密监督（窗口重叠仍 ≤ 57/60，非平凡）。
"""
from __future__ import annotations

from . import pretrain_v11, pretrain_v15, pretrain_v18  # noqa: F401

pretrain_v11.DELTA_STEP = 3

if __name__ == "__main__":
    pretrain_v15.main()
