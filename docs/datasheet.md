# Datasheet: CareerTraj corpora

Following the Datasheets for Datasets schema (Gebru et al., 2021).

## Motivation

The corpora were built to study career prediction in competitive domains under a common causal protocol: the same three task families (T1 career milestones, T2 match outcomes, T3 future win or scoring rates) are instantiated per domain from publicly available professional records. The benchmark targets researchers in temporal representation learning, talent identification, and tabular or sequence baselines, and practitioners who need leakage-free evaluation.

## Composition

Each record describes one player's participation in one match or game: the result and scoreline, per-match performance channels (serve and return statistics in tennis; game metadata in chess and Go), opponent and context fields (opponent rating, calendar gap, age, tournament tier or equivalent), and timestamps.

| Domain | Records | Players | Coverage |
| --- | ---: | ---: | --- |
| Tennis | 1,170,372 player-match records (585,186 matches) | 19,664 | ATP/WTA main draws, ATP qualifying and Challenger, WTA 50k+ ITF events |
| Chess | 17.6M player-game records | 31,156 | Lichess Elite 2021 monthly files (standard games, 2400+ vs 2200+, bullet excluded) |
| Go | 91,288 games | 582 evaluated (>=60 games) | Professional game records, CWI collection |

All records describe public professional activity (player names, nationalities, and birth years as published by the tours and sites); no private or sensitive attributes are collected.

## Collection process

* **Tennis:** mirrored from Jeff Sackmann's match CSV archives (ATP and WTA tours, qualifying, Challenger, futures/ITF), see `scripts/download_data.py`.
* **Chess:** the January to December 2021 monthly files of the Lichess Elite database, itself filtered from the CC0 lichess.org exports.
* **Go:** Brouwer's public-domain collection of professional game records (CWI).

All sources are public downloads requiring no registration.

## Preprocessing

* Tennis matches ending in retirement, walkover, or default are removed.
* Records are deduplicated across mirrors; Elo (and Glicko-2 in tennis) are recomputed on the full corpus from scratch.
* Numeric channels are z-scored per tour on training-split players only, so no test-period statistics enter normalization.
* Player sequences are cut into fixed lookback windows (50 matches or games); hashed player-level partitioning assigns each player to exactly one split.
* Pre-training observes only windows ending before the corpus cutoff (tennis and Go: 2021-12-31; chess: 2021-09-30); all downstream labels are computed strictly after each prediction point.
* Split definitions, hashes, and cutoffs are versioned with the release (`data/processed/splits*.json`).

## Uses

The corpora support the three benchmark task families and are suitable for evaluating sequence encoders, tabular foundation models, and rating systems under leakage-controlled conditions. Predictions summarize historical records and should not serve as the sole basis for consequential decisions about individual athletes or players.

## Distribution

| Domain | Source license | Redistribution |
| --- | --- | --- |
| Tennis | CC BY-NC-SA 4.0 | Download + alignment scripts and checksums; no raw re-hosting |
| Chess | CC0 1.0 | Processed records may be redistributed |
| Go | Public domain | Processed records may be redistributed |

Code is released under the MIT license in this repository; processed corpora, splits, and pre-trained checkpoints are archived on Zenodo (DOI `TODO-ZENODO-DOI`).

## Maintenance

The repository is maintained by the authors; issues and task proposals are reviewed through the tracker. Corpora, splits, and checkpoints carry version tags; extensions (for example, appending post-cutoff seasons) are released as new versions so that results reported in the paper remain reproducible against the versioned artifacts.
