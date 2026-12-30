# Evaluation protocol

The benchmark's causal protocol in one page. Every reported number in the paper follows this file; the per-task summary below mirrors Table 9 of the paper.

## Principles

1. **Player-level partitioning.** Players are assigned to train/validation/test (8:1:1) by a deterministic hash of the player id (`careertraj.split`). A player's entire match history lives in exactly one split. The canonical tennis split is versioned in the repository (`configs/splits_v2.json`) and `scripts/build_v7_data.py` regenerates it from the hash and asserts zero drift against that file; split determinism is also asserted by `tests/test_leakage.py`.
2. **Temporal cutoffs.** Pre-training observes only windows ending before the corpus cutoff (tennis and Go: 2021-12-31; chess: 2021-09-30). All downstream labels are computed from records strictly after each prediction point.
3. **Gradient isolation.** Every player evaluated on T1 is removed from gradient-based pre-training entirely. A stricter control additionally removes the eligibility cohort from the early-stopping validation split; headline results are preserved (paper, Appendix A.6).
4. **Normalization discipline.** Scalers (z-score, token scalers) are fit on training-split players only.
5. **Prospective labels.** Milestones are prospective by construction: no evaluated player had reached any milestone by the prediction cutoff (earliest attainment is documented in the paper).

## Tasks

* **T1 (career scale).** From the first 50 professional matches (tennis) or games (chess, Go), predict career milestones: ranking thresholds (Top-50/20/10/5) and at least one Grand Slam singles title (tennis); peak-rating tiers (chess, Go) and winning at least one game in the seven major Japanese title events (Go). Readout: frozen states + ExtraTrees; three-seed ensemble, pooled out-of-fold scoring.
* **T2 (match scale).** Predict single-match outcomes prospectively (tennis: 68,481 matches, 2023+). Adaptation: last-two-layer fine-tuning of the pre-trained encoder.
* **T3 (state scale).** Forecast win rate over future match bins (1-5, 6-10, 11-20, 21-40) and a six-month calendar horizon. Readout: frozen states + ridge regression; three seeds, predictions averaged before scoring.

## Per-task summary

| Task | Pre-train exclusion | Corpus cutoff | Test set | Seeds | Adaptation |
| --- | --- | --- | --- | --- | --- |
| T1 career (tennis) | All 1,148 evaluation players removed from training | 2021-12-31 | Pooled OOF, cohort A (n = 1,148) | 3 | Frozen + ExtraTrees |
| T1 scouting backtest | Same gradient isolation as T1 | 2021-12-31 | Panel A: 977 players (debut 2005-2016), 5-fold CV; Panel B: 105 players (debut 2017+) | 3 | Frozen + ExtraTrees |
| T1 late-debut / cases | Outcomes postdate cutoff; 73/468 players have earlier windows in the corpus | 2021-12-31 | Players debuting 2017+ (n = 468); 11 named case players | 1 (seed 42) | Frozen + ExtraTrees |
| T2 match (tennis) | Hashed player-level split | 2021-12-31 | 68,481 matches, 2023+ | 3 | Last-2-layer fine-tune |
| T3 state (tennis) | Hashed player-level split | 2021-12-31 | 8,218 / 8,127 points, 2023+ | 3 | Frozen + ridge |
| Chess mirrors | Hashed player-level split | 2021-09-30 | Oct-Dec 2021 tasks; milestones on 3,982 val+test players (1,822/771/318 positives at the three tiers) | 1 | Frozen / last2 |
| Go mirrors | Hashed player-level split | 2021-12-31 | 266 evaluation players (64 held out; the top-5% tier has a single held-out positive) | 1 | Frozen |

## Baselines

Fixed configurations, documented in the paper's Appendix A.2: handcrafted aggregates + ExtraTrees / ridge; rating systems (Elo, Glicko-2); tabular foundation models (TabPFN, TabICL, TabDPT); gradient-boosted trees (XGBoost, LightGBM); an end-to-end supervised control sharing the backbone, corpus, and training budget; lightweight supervised sequence baselines trained end-to-end within each cross-validation fold on identical inputs (a two-layer GRU, a 1D-CNN, and a linear probe on the frozen states; `src/careertraj/experiments/fig6_t1_seqsup.py`); and objective ablations (reconstruction-only, autoregressive, contrastive-only, dynamics-only).
