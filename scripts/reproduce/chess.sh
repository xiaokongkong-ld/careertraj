#!/usr/bin/env bash
# Reproduce Table 7 (chess mirrors on Lichess Elite 2021).
# Expects the 12 monthly zips in domains/chess/ (scripts/download_data.py --domain chess).
set -euo pipefail
cd "$(dirname "$0")/../../domains/chess"
PY=${PY:-python}

echo "===== PARSE ELITE PGNs ====="
$PY parse_elite.py
echo "===== BUILD WINDOWS ====="
$PY build_windows.py
for ARM in damped recon ar; do
  echo "===== PRETRAIN ${ARM} ====="
  $PY chess_pretrain.py --arm ${ARM}
  echo "===== EMBED + EVAL ${ARM} ====="
  $PY chess_embed.py embed --arm ${ARM}
  $PY chess_embed.py t1 --arm ${ARM}
  $PY chess_embed.py t3 --arm ${ARM}
done
echo "===== TABULAR FM BASELINES (T1) ====="
$PY chess_t1_tabfm.py
echo "===== T2 (damped arm) ====="
$PY chess_t2.py --arm damped
echo "CHESS_DONE"
