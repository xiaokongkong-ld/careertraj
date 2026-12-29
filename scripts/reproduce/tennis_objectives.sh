#!/usr/bin/env bash
# Reproduce Table 6 (pre-training objective study: recon-only and
# autoregressive arms, three seeds each, then pooled comparison).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || PY=${PY:-python}

export CAREERTRAJ_PLAYER_MATCHES=$ROOT/data/processed/player_matches_v2.parquet
export CAREERTRAJ_TOKEN_SCALER=$ROOT/data/processed/token_scaler_v2.json
export CAREERTRAJ_OPP_VOCAB=$ROOT/data/processed/opp_vocab_v2.json
export CAREERTRAJ_DUALCLOCK=1

for ARM in recononly ar; do
  for SEED in 42 123 2024; do
    RUN=pretrain_v18_${ARM}_hoxp_s${SEED}
    TAG=$([ "$ARM" = "recononly" ] && echo "v18ro_s${SEED}" || echo "v18ar_s${SEED}")
    echo "===== TRAIN ${RUN} ====="
    CAREERTRAJ_STATE_WINDOWS=$ROOT/data/processed/state_windows_v2_le2021.parquet \
    CAREERTRAJ_SPLITS=$ROOT/data/processed/splits_t1holdout_xp.json \
      $PY -m careertraj.pretrain_v18 --config ${RUN}.yaml
    echo "===== EMBED + T1 ${TAG} ====="
    CAREERTRAJ_STATE_WINDOWS=$ROOT/data/processed/state_windows_v2.parquet \
    CAREERTRAJ_SPLITS=$ROOT/data/processed/splits_v2.json \
      $PY -m careertraj.embed --ckpt results/checkpoints/${RUN}_best.pt --tag _${TAG}
    CAREERTRAJ_STATE_WINDOWS=$ROOT/data/processed/state_windows_v2.parquet \
    CAREERTRAJ_SPLITS=$ROOT/data/processed/splits_v2.json \
      $PY -m careertraj.experiments.fig6_t1_topn \
        --emb-tag ${RUN}_best_${TAG} --tag ${TAG}
  done
done

echo "===== POOL OBJECTIVE ARMS ====="
$PY -m careertraj.experiments.fig_objective_3seed
echo "TENNIS_OBJECTIVES_DONE"
