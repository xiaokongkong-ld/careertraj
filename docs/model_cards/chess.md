# Model card: CareerTraj chess checkpoint

* **Weights:** `chess_damped_best.pt` (joint objective) and `chess_recon_best.pt` / `chess_ar_best.pt` (objective arms); archived on Zenodo, DOI `TODO-ZENODO-DOI`.
* **Architecture:** same backbone recipe as the tennis checkpoint (Transformer encoder over 50-game windows), trained by `domains/chess/chess_pretrain.py`.
* **Training data:** Lichess Elite 2021 player-game windows ending on or before 2021-09-30 (17.6M player-game records, 31,156 players; hashed player-level split).
* **Intended use:** cross-domain replication of the benchmark tasks (rating milestones, future scoring rates, game outcomes); frozen probes and lightweight fine-tuning.
* **Metrics:** paper Table 7 (T1 milestone AUC 0.984/0.989/0.990 at >=2500/2600/2700; T3 R2 up to 0.392 at 40 games; T2 AUC 0.649).
* **Out of scope:** fair-play detection, account-level decisions, or any use targeting individual players.
