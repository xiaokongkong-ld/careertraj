#!/usr/bin/env bash
# Reproduce Table 5 (T3 tennis: future match bins + 6-month win rate).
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

echo "===== GRID STATES ====="
$PY -m careertraj.experiments.fig_grid_states --ckpts pretrain_v18_dual_main_best
echo "===== T3 GRID (match bins) ====="
$PY -m careertraj.experiments.fig_grid_v18main
echo "===== T3 6-MONTH ====="
$PY -m careertraj.experiments.fig_grid_time6mo_v18main
echo "TENNIS_T3_DONE"
