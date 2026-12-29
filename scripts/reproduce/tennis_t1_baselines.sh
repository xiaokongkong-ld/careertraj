#!/usr/bin/env bash
# Lightweight supervised sequence baselines for T1 (Table 1 rows):
# end-to-end GRU and 1D-CNN on the same windows and CV protocol as the main
# model, plus a linear probe on frozen states.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || PY=${PY:-python}

export CAREERTRAJ_PLAYER_MATCHES=$ROOT/data/processed/player_matches_v2.parquet
export CAREERTRAJ_TOKEN_SCALER=$ROOT/data/processed/token_scaler_v2.json
export CAREERTRAJ_OPP_VOCAB=$ROOT/data/processed/opp_vocab_v2.json
export CAREERTRAJ_SPLITS=$ROOT/data/processed/splits_v2.json

for ARM in gru cnn; do
  echo "===== T1 seqsup ${ARM} ====="
  $PY -m careertraj.experiments.fig6_t1_seqsup --arm ${ARM}
done
echo "===== T1 linear probe (frozen states) ====="
$PY -m careertraj.experiments.fig6_t1_seqsup --arm linprobe \
  --emb-tag pretrain_v18_dual_hoxp_s42_best_2005_v2
echo "T1_BASELINES_DONE"
