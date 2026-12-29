# 扩容版全隔离划分：train = (v2.train ∪ v2.test) − T1队列；val 沿用 v2.val（仅用于选 checkpoint）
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
print("T1 cohort:", len(t1_players))

splits = json.load(open(PROC / "splits_v2.json"))
pl = splits["players"]
new_train = [p for p in (list(pl["train"]) + list(pl["test"])) if str(p) not in t1_players]
print(f"train {len(pl['train'])}+{len(pl['test'])} -> {len(new_train)}; val unchanged {len(pl['val'])}")
pl["train"] = new_train
pl["test"] = []
splits["n_players"] = {"train": len(new_train), "val": len(pl["val"]), "test": 0}
splits["version"] = "v2-t1holdout-xp"
out = PROC / "splits_t1holdout_xp.json"
json.dump(splits, open(out, "w"))
print("saved", out)
