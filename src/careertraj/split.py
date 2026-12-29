"""选手级 8:1:1 划分（防泄漏的唯一权威实现）。

规则：
- 按 player_id 划分，任何选手的全部比赛/窗口只属于一个 split；
- 划分结果落盘 data/processed/splits.json，全项目（预训练、Fig 实验、CareerBench）只准读这份文件；
- 种子固定，重跑必须得到完全相同的结果（tests/test_leakage.py 会断言）。
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from .paths import PLAYER_MATCHES_PARQUET, PROJECT_ROOT, SPLITS_JSON

RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
SPLIT_VERSION = "v1"  # 改了划分逻辑才升版本，升版本必须同步通知所有下游实验


def _stable_bucket(player_id: str) -> float:
    """player_id -> [0,1) 稳定哈希桶，跨进程/跨机器可复现。"""
    h = hashlib.sha256(f"careertraj-split-{SPLIT_VERSION}-{player_id}".encode()).hexdigest()
    return int(h[:12], 16) / float(0xFFFFFFFFFFFF)


def assign_split(player_id: str) -> str:
    b = _stable_bucket(str(player_id))
    if b < RATIOS["train"]:
        return "train"
    if b < RATIOS["train"] + RATIOS["val"]:
        return "val"
    return "test"


def build_splits(save: bool = True) -> dict[str, list[str]]:
    """从 player_matches.parquet 生成划分并落盘。返回 {split: [player_id, ...]}。

    若仓库带有权威划分文件（configs/splits_v2.json），把其中的选手全集并入
    哈希输入：这些选手包含已从语料消失的"幽灵选手"，保留它们才能保证
    历史划分逐位不变（step_splits 另断言与权威文件零漂移）。
    """
    players = set(
        pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=["player_id"])["player_id"]
        .astype(str)
        .unique()
    )
    canonical = PROJECT_ROOT / "configs" / "splits_v2.json"
    if canonical.exists():
        players |= {
            p
            for ps in json.loads(canonical.read_text(encoding="utf-8"))["players"].values()
            for p in ps
        }
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for pid in sorted(players):
        splits[assign_split(pid)].append(pid)
    if save:
        SPLITS_JSON.write_text(
            json.dumps(
                {
                    "version": SPLIT_VERSION,
                    "ratios": RATIOS,
                    "n_players": {k: len(v) for k, v in splits.items()},
                    "players": splits,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
    return splits


def load_splits() -> dict[str, list[str]]:
    """读取已落盘的划分；不存在则报错（必须先显式 build，避免隐式重划）。"""
    if not SPLITS_JSON.exists():
        raise FileNotFoundError(
            f"{SPLITS_JSON} 不存在，先运行 python -m careertraj.split 生成划分"
        )
    return json.loads(SPLITS_JSON.read_text(encoding="utf-8"))["players"]


if __name__ == "__main__":
    splits = build_splits()
    total = sum(len(v) for v in splits.values())
    for k, v in splits.items():
        print(f"{k}: {len(v)} players ({len(v)/total:.1%})")
    print(f"saved -> {SPLITS_JSON}")
