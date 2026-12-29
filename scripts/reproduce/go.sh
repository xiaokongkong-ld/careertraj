#!/usr/bin/env bash
# Reproduce Table 16 (Go mirrors on the CWI game collection).
# Expects domains/go/games/ (scripts/download_data.py --domain go).
set -euo pipefail
cd "$(dirname "$0")/../../domains/go"
PY=${PY:-python}

echo "===== BUILD MATCH TABLE ====="
$PY build_go_matches.py
echo "===== BUILD WINDOWS ====="
$PY build_go_windows.py
for ARM in damped recon; do
  echo "===== PRETRAIN ${ARM} ====="
  $PY go_pretrain.py --arm ${ARM}
  echo "===== EMBED + EVAL ${ARM} ====="
  $PY go_eval.py embed --arm ${ARM}
  $PY go_eval.py t1 --arm ${ARM}
done
echo "GO_DONE"
