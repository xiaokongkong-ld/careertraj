"""v7（challenger 时代）数据产物一键构建：splits / windows / scaler / clusters / opp_vocab。

所有产物带 _v2 后缀，不碰 v1 时代文件。子步骤通过环境变量指向 v2 路径。
运行：./.venv/Scripts/python.exe scripts/build_v7_data.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = Path(sys.executable)
PROC = ROOT / "data" / "processed"
CANONICAL_SPLITS = ROOT / "configs" / "splits_v2.json"

PM_V2 = PROC / "player_matches_v2.parquet"
SPLITS_V2 = PROC / "splits_v2.json"
WINDOWS_V2 = PROC / "state_windows_v2.parquet"
SCALER_V2 = PROC / "state_windows_v2_scaler.json"
TOKEN_SCALER_V2 = PROC / "token_scaler_v2.json"
CLUSTERS_V2 = PROC / "window_clusters_v2.parquet"
OPP_VOCAB_V2 = PROC / "opp_vocab_v2.json"


def env() -> dict:
    e = os.environ.copy()
    e.update({
        "CAREERTRAJ_PLAYER_MATCHES": str(PM_V2),
        "CAREERTRAJ_SPLITS": str(SPLITS_V2),
        "CAREERTRAJ_STATE_WINDOWS": str(WINDOWS_V2),
        "CAREERTRAJ_STATE_SCALER": str(SCALER_V2),
        "CAREERTRAJ_TOKEN_SCALER": str(TOKEN_SCALER_V2),
        "CAREERTRAJ_CLUSTERS": str(CLUSTERS_V2),
        "CAREERTRAJ_OPP_VOCAB": str(OPP_VOCAB_V2),
        "PYTHONPATH": str(ROOT / "src"),
    })
    return e


def step_splits():
    """Regenerate the player split from the deterministic hash and verify it
    against the canonical, versioned file shipped in configs/splits_v2.json
    (drift must be 0). The canonical set also retains the two ghost players
    that disappeared from the v2 corpus, so historical assignments never move."""
    sys.path.insert(0, str(ROOT / "src"))
    from careertraj.split import assign_split
    players = set((pd.read_parquet(PM_V2, columns=["player_id"])["player_id"]
                   .astype(str).unique()))
    canonical = json.loads(CANONICAL_SPLITS.read_text())["players"]
    canonical_map = {p: s for s, ps in canonical.items() for p in ps}
    players |= set(canonical_map)
    splits = {"train": [], "val": [], "test": []}
    for pid in sorted(players):
        splits[assign_split(pid)].append(pid)
    new_map = {p: s for s, ps in splits.items() for p in ps}
    drift = sum(1 for p, s in canonical_map.items() if new_map.get(p) != s)
    print(f"[splits] total={len(players)} drift_vs_canonical={drift} "
          f"(must be 0)", flush=True)
    assert drift == 0
    SPLITS_V2.write_text(json.dumps({
        "version": "v1", "ratios": {"train": .8, "val": .1, "test": .1},
        "n_players": {k: len(v) for k, v in splits.items()},
        "players": splits}, ensure_ascii=False, indent=1))


def run(mod_cmd: list[str], label: str):
    print(f"[{label}] ...", flush=True)
    r = subprocess.run([str(PY), *mod_cmd], cwd=ROOT, env=env(),
                       capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    for line in tail:
        print("   ", line, flush=True)
    if r.returncode != 0:
        print((r.stdout + r.stderr)[-3000:], flush=True)
        raise SystemExit(f"{label} failed")


def step_opp_vocab():
    """top-4095 对手词表：train 选手、2010+、非团体赛的 token 频次。"""
    sys.path.insert(0, str(ROOT / "src"))
    pm = pd.read_parquet(PM_V2, columns=["player_id", "opp_id", "date", "tier"])
    pm["date"] = pd.to_datetime(pm["date"])
    pm = pm[(pm["date"] >= "2010-01-01") & (pm["tier"] != "team")]
    splits = json.loads(SPLITS_V2.read_text())["players"]
    pm = pm[pm["player_id"].astype(str).isin(set(splits["train"]))]
    top = pm["opp_id"].astype(str).value_counts().head(4095)
    vocab = {pid: i + 1 for i, pid in enumerate(top.index)}  # 0 = OOV
    OPP_VOCAB_V2.write_text(json.dumps({"n_opp": 4096, "vocab": vocab}))
    print(f"[opp_vocab] size={len(vocab)}", flush=True)


if __name__ == "__main__":
    step_splits()
    step_opp_vocab()
    run(["-m", "careertraj.state_windows", "--tag", "_v2"], "state_windows")
    # token scaler 用 v2 路径重拟合
    run(["-c", "from careertraj.dataset import fit_token_scaler; "
         "fit_token_scaler(); print('token scaler saved')"], "token_scaler")
    run(["-c", "from careertraj.clusters import build_clusters; "
         "build_clusters(n_clusters=16)"], "clusters")
    print("ALL V7 DATA ARTIFACTS DONE", flush=True)
