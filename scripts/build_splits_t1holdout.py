# 构建 T1 全隔离划分：把 T1 评估队列（2005-2016 出道、>=60 场）从 train 中剔除
# Portable version: resolves everything relative to the repository root.
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

os.environ.setdefault("CAREERTRAJ_PLAYER_MATCHES", str(PROC / "player_matches_v2.parquet"))
os.environ.setdefault("CAREERTRAJ_SPLITS", str(PROC / "splits_v2.json"))
os.environ.setdefault("CAREERTRAJ_STATE_WINDOWS", str(PROC / "state_windows_v2.parquet"))
os.environ.setdefault("CAREERTRAJ_TOKEN_SCALER", str(PROC / "token_scaler_v2.json"))
os.environ.setdefault("CAREERTRAJ_OPP_VOCAB", str(PROC / "opp_vocab_v2.json"))

sys.path.insert(0, str(ROOT / "src"))
from careertraj.experiments.fig6_t1 import build_labels
from careertraj.experiments.fig6_t1_finetune import PlayerWindowDataset

data = PlayerWindowDataset(60, window_end=None, max_windows=7, windows_name="state_windows_2005_v2.parquet")
lab = build_labels()
lab.index = lab.index.astype(str)
first = lab["first_match_date"].astype(str)
coh = lab[(lab["n_matches"] >= 60) & (first >= "2005-01-01") & (first <= "2016-12-31")].index
t1_players = set(str(p) for p in coh if p in data.player_windows)
print("T1 cohort (superset):", len(t1_players))

splits = json.load(open(PROC / "splits_v2.json"))
pl = splits["players"]
before = len(pl["train"])
pl["train"] = [p for p in pl["train"] if str(p) not in t1_players]
moved = before - len(pl["train"])
print(f"moved {moved} T1 players out of train ({before} -> {len(pl['train'])})")
splits["n_players"]["train"] = len(pl["train"])
splits["version"] = "v2-t1holdout"
out = PROC / "splits_t1holdout.json"
json.dump(splits, open(out, "w"))
print("saved", out)
