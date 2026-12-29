#!/usr/bin/env bash
# Reproduce Table 2 (scouting backtest): both panels and all sensitivity
# variants, end to end from the built corpus and the three main checkpoints.
#
# Expected console anchors (paper Table 2):
#   Panel A top20_3y: n=975, pos=36; embed AUC 0.9267 / PR 0.4362 / 28-of-104
#   Panel B:          n_eval=105, n_pos=11; embed AUC 0.8994 / PR 0.5949 / 5-of-11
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

# 1. Extended state windows from 2005 (candidates of both panels draw on this
#    file; skipped when already built).
if [ ! -f data/processed/state_windows_2005_v2.parquet ]; then
  echo "===== build state_windows_2005_v2 ====="
  $PY -m careertraj.state_windows --config state_windows_2005 --tag _2005_v2
fi

# 2. Embed the three main checkpoints over these windows (skipped when the
#    embeddings already exist). Checkpoints come from Zenodo (see README) or
#    from scripts/reproduce/tennis_t1.sh.
for SEED in s42 s123 s2024; do
  CKPT=results/checkpoints/pretrain_v18_dual_hoxp_${SEED}_best.pt
  EMB=data/processed/embeddings_pretrain_v18_dual_hoxp_${SEED}_best_2005_v2.npy
  if [ ! -f "$EMB" ]; then
    [ -f "$CKPT" ] || { echo "missing checkpoint $CKPT (see README: Zenodo)"; exit 1; }
    echo "===== embed $SEED ====="
    $PY -m careertraj.embed --ckpt "$CKPT" \
        --windows data/processed/state_windows_2005_v2.parquet --tag _2005_v2
  fi
done

# 3. Scouting backtest: cohort construction, readouts, metrics, bootstrap.
$PY -m careertraj.experiments.fig6_t1_scout
echo "TENNIS_SCOUT_DONE"
