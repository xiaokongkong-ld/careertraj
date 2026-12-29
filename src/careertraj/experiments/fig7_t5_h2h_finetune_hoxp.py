# -*- coding: utf-8 -*-
"""T2 一权重版驱动：同一严格隔离 checkpoint（hoxp s42）做单场胜负微调。
覆盖 fig7_t5_h2h_finetune 的 EMB_STEM（H2H 银行换成 hoxp 版）后调其 main。"""
import sys

import careertraj.experiments.fig7_t5_h2h_finetune as m

m.EMB_STEM = "pretrain_v18_dual_hoxp_s42_best"

sys.argv = [
    "fig7_t5_h2h_finetune_hoxp",
    "--mode", "last2",
    "--ckpt", str(Path(__file__).resolve().parents[3] / "results" / "checkpoints" / "pretrain_v18_dual_hoxp_s42_best.pt"),
    "--cache", str(Path(__file__).resolve().parents[3] / "data" / "processed" / "fig7_t5_h2hft_cache_hoxp.npz"),
    "--out", "fig7_t5_h2h_finetune_hoxp_s42.json",
]

if __name__ == "__main__":
    m.main()
