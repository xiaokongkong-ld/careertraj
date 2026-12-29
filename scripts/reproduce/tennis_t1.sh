#!/usr/bin/env bash
# Reproduce Table 1 (T1 tennis, three-seed ensemble, gradient-isolated).
# Trains the three hoxp seeds, dumps embeddings, runs the T1 probe per seed,
# then pools OOF predictions across seeds (fig_objective_3seed, joint arm).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || PY=${PY:-python}

export CAREERTRAJ_PLAYER_MATCHES=$ROOT/data/processed/player_matches_v2.parquet
export CAREERTRAJ_TOKEN_SCALER=$ROOT/data/processed/token_scaler_v2.json
export CAREERTRAJ_OPP_VOCAB=$ROOT/data/processed/opp_vocab_v2.json
export CAREERTRAJ_DUALCLOCK=1

for SEED in 42 123 2024; do
  echo "===== TRAIN hoxp s${SEED} ====="
  CAREERTRAJ_STATE_WINDOWS=$ROOT/data/processed/state_windows_v2_le2021.parquet \
  CAREERTRAJ_SPLITS=$ROOT/data/processed/splits_t1holdout_xp.json \
    $PY -m careertraj.pretrain_v18 --config pretrain_v18_dual_hoxp_s${SEED}.yaml

  TAG=$([ "$SEED" = "42" ] && echo "v18hoxp" || echo "v18ho_s${SEED}")
  echo "===== EMBED + T1 ${TAG} ====="
  CAREERTRAJ_STATE_WINDOWS=$ROOT/data/processed/state_windows_v2.parquet \
  CAREERTRAJ_SPLITS=$ROOT/data/processed/splits_v2.json \
    $PY -m careertraj.embed \
      --ckpt results/checkpoints/pretrain_v18_dual_hoxp_s${SEED}_best.pt --tag _${TAG}
  CAREERTRAJ_STATE_WINDOWS=$ROOT/data/processed/state_windows_v2.parquet \
  CAREERTRAJ_SPLITS=$ROOT/data/processed/splits_v2.json \
    $PY -m careertraj.experiments.fig6_t1_topn \
      --emb-tag pretrain_v18_dual_hoxp_s${SEED}_best_${TAG} --tag ${TAG}
done

echo "===== POOL 3-SEED OOF (joint arm) ====="
$PY -m careertraj.experiments.fig_objective_3seed
echo "TENNIS_T1_DONE"
