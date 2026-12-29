#!/usr/bin/env bash
# Reproduce Table 2 (scouting backtest, prospective panels).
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

$PY -m careertraj.experiments.fig6_t1_prospective
echo "TENNIS_SCOUT_DONE"
