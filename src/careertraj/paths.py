"""路径解析：统一从 configs/paths.yaml 读取，代码内禁止硬编码绝对路径。

v7+ 支持用环境变量覆盖关键产物路径（challenger 数据管线与旧产物并存）：
CAREERTRAJ_MATCHES / CAREERTRAJ_PLAYER_MATCHES / CAREERTRAJ_SPLITS /
CAREERTRAJ_STATE_WINDOWS / CAREERTRAJ_STATE_SCALER / CAREERTRAJ_OPP_VOCAB /
CAREERTRAJ_TOKEN_SCALER / CAREERTRAJ_CLUSTERS
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml


def _env(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v) if v else default

# 项目根 = 本文件上三级（src/careertraj/paths.py -> careertraj/）
PROJECT_ROOT = Path(__file__).resolve().parents[2]

_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "paths.yaml").read_text(encoding="utf-8"))

# data_root 支持环境变量覆盖；相对路径解析为项目根下的路径，保证克隆即可用
_data_root = os.environ.get("CAREERTRAJ_DATA_ROOT", _cfg["data_root"])
DATA_ROOT = Path(_data_root)
if not DATA_ROOT.is_absolute():
    DATA_ROOT = (PROJECT_ROOT / DATA_ROOT).resolve()
RAW_DIR = DATA_ROOT / _cfg["raw_dir"]
PROCESSED_DIR = DATA_ROOT / _cfg["processed_dir"]
RESULTS_DIR = DATA_ROOT / _cfg["results_dir"]
FIGURES_DIR = DATA_ROOT / _cfg["figures_dir"]
TABLES_DIR = DATA_ROOT / _cfg["tables_dir"]

# 关键产物路径
MATCHES_PARQUET = _env("CAREERTRAJ_MATCHES", PROCESSED_DIR / "matches.parquet")
PLAYER_MATCHES_PARQUET = _env("CAREERTRAJ_PLAYER_MATCHES", PROCESSED_DIR / "player_matches.parquet")
EVENTS_PARQUET = PROCESSED_DIR / "events.parquet"
SPLITS_JSON = _env("CAREERTRAJ_SPLITS", PROCESSED_DIR / "splits.json")
STATE_WINDOWS_PARQUET = _env("CAREERTRAJ_STATE_WINDOWS", PROCESSED_DIR / "state_windows.parquet")
STATE_SCALER_JSON = _env("CAREERTRAJ_STATE_SCALER", PROCESSED_DIR / "state_windows_scaler.json")
OPP_VOCAB_JSON = _env("CAREERTRAJ_OPP_VOCAB", PROCESSED_DIR / "opp_vocab.json")

assert DATA_ROOT.exists(), f"data_root 不存在: {DATA_ROOT}"
