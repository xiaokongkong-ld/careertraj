"""Point the test suite at the canonical v2 artifacts when they exist.

The reproduce scripts under scripts/reproduce/ export these variables
explicitly. For a bare ``pytest tests/`` run right after the corpus
builders, default them here so the leakage tests execute instead of
skipping. Explicit environment settings always win (setdefault).
"""
from __future__ import annotations

import os
from pathlib import Path

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"

_DEFAULTS = {
    "CAREERTRAJ_MATCHES": "matches_v2.parquet",
    "CAREERTRAJ_PLAYER_MATCHES": "player_matches_v2.parquet",
    "CAREERTRAJ_SPLITS": "splits_v2.json",
    "CAREERTRAJ_STATE_WINDOWS": "state_windows_v2.parquet",
    "CAREERTRAJ_STATE_SCALER": "state_windows_v2_scaler.json",
    "CAREERTRAJ_TOKEN_SCALER": "token_scaler_v2.json",
    "CAREERTRAJ_OPP_VOCAB": "opp_vocab_v2.json",
}

for _var, _fname in _DEFAULTS.items():
    _path = PROC / _fname
    if _path.exists():
        os.environ.setdefault(_var, str(_path))
