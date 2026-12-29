# Model card: CareerTraj Go checkpoint

* **Weights:** `go_damped_best.pt` (joint objective) and `go_recon_best.pt`; archived on Zenodo, DOI `TODO-ZENODO-DOI`.
* **Architecture:** same backbone recipe as the tennis checkpoint, trained by `domains/go/go_pretrain.py` on 50-game windows.
* **Training data:** Brouwer collection (CWI, public domain), 91,288 professional games; pre-training windows end 2021-12-31; cohort = 582 players with at least 60 games.
* **Intended use:** cross-domain replication (peak-rating tiers, major-title wins); frozen probes.
* **Metrics:** paper Table 16 (top-10% tier AUC 0.990 vs 0.802 handcrafted; title wins 0.975 vs 0.546 rating-only).
* **Out of scope:** consequential decisions about individual players.
