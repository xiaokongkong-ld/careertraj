#!/usr/bin/env bash
# Reproduce Table 4 (T2 tennis match outcome, 2023+, last-2-layer fine-tune).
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

for SEED in 42 123 2024; do
  echo "===== T2 fine-tune hoxp s${SEED} ====="
  $PY -m careertraj.experiments.fig7_t5_finetune_v16 \
    --ckpt results/checkpoints/pretrain_v18_dual_hoxp_s${SEED}_best.pt \
    --out fig7_t5_finetune_v18ho_s${SEED}.json \
    --dump-preds fig7_t5_finetune_v18ho_s${SEED}_preds.npz
done
echo "TENNIS_T2_DONE"
