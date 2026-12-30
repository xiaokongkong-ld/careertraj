#!/usr/bin/env bash
# Reproduce Table 5 (T3 tennis: future match bins + 6-month win rate).
# Headline numbers are the three-seed prediction ensemble over the
# gradient-isolated hoxp pre-training runs (s42 / s123 / s2024):
# a ridge readout is fit per seed and test predictions are averaged
# before scoring, as for T1/T2.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || PY=${PY:-python}

export CAREERTRAJ_PLAYER_MATCHES=$ROOT/data/processed/player_matches_v2.parquet
export CAREERTRAJ_TOKEN_SCALER=$ROOT/data/processed/token_scaler_v2.json
export CAREERTRAJ_OPP_VOCAB=$ROOT/data/processed/opp_vocab_v2.json
export CAREERTRAJ_STATE_WINDOWS=$ROOT/data/processed/state_windows_v2.parquet
export CAREERTRAJ_SPLITS=$ROOT/data/processed/splits_v2.json

echo "===== GRID STATES (3 hoxp seeds) ====="
$PY -m careertraj.experiments.fig_grid_states --ckpts \
    pretrain_v18_dual_hoxp_s42_best \
    pretrain_v18_dual_hoxp_s123_best \
    pretrain_v18_dual_hoxp_s2024_best
echo "===== T3 THREE-SEED ENSEMBLE (match bins + 6-month) ====="
$PY -m careertraj.experiments.fig_grid_t3_ens
echo "TENNIS_T3_DONE"
