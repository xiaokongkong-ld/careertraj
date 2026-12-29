# Model card: CareerTraj tennis checkpoint

* **Weights:** `pretrain_v18_dual_main_best.pt` (seed 42) plus seeds 123/2024 (`pretrain_v18_dual_hoxp_s*_best.pt`) for the T1 ensemble; archived on Zenodo, DOI `TODO-ZENODO-DOI`.
* **Architecture:** 8-layer Transformer encoder, d_model 512, 8 heads, 26M parameters; input = sequences of match tokens (24 z-scored numeric channels + surface/tier embeddings + Time2Vec calendar gap); dual-clock first-order dynamics head (match clock + calendar clock) over a 128-d projection.
* **Objective:** joint masked-token reconstruction + future-state prediction (delta 10-60 matches) + temporal contrastive loss (weight 0.01).
* **Training data:** tennis corpus windows ending on or before 2021-12-31 (63,560 windows); T1 evaluation players excluded from gradient updates.
* **Optimization:** AdamW, lr 3e-4, weight decay 0.01, batch 256, 40 epochs, bf16; about 1 GPU-hour on an RTX 5080 (16 GB).
* **Intended use:** frozen feature extractor for the benchmark's T1/T3 probes and initialization for T2 fine-tuning; research on career prediction and representation learning.
* **Out of scope:** betting or consequential decisions about individual athletes; predictions summarize historical records only.
* **Metrics:** see README headline table and the paper (Tables 1-6).
