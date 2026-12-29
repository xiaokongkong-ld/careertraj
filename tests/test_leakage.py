"""数据泄漏检测测试（HANDOFF §5 强制要求：必须先写测试再训练）。

覆盖：
1. 划分本身：三集合互不相交、覆盖全部选手、可复现；
2. 下游数据：窗口数据集中任何选手只属于一个 split；
3. scaler：只用 train 选手拟合（用全量选手重算会得到不同参数）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from careertraj.paths import PLAYER_MATCHES_PARQUET, STATE_WINDOWS_PARQUET
from careertraj.split import build_splits, load_splits
from careertraj.state_windows import feature_columns, fit_scaler, load_config


@pytest.fixture(scope="module")
def splits() -> dict[str, list[str]]:
    try:
        return load_splits()
    except FileNotFoundError:
        pytest.skip(
            "splits not built yet; run scripts/download_data.py --domain tennis "
            "and the corpus builders first (see README)"
        )


def test_splits_disjoint_and_complete(splits):
    train, val, test = (set(splits[k]) for k in ("train", "val", "test"))
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    pm_players = set(
        pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=["player_id"])["player_id"]
        .astype(str)
        .unique()
    )
    # 划分可以是语料选手的超集：权威文件保留已从语料消失的幽灵选手，
    # 以保证历史划分逐位不变；反向（语料选手缺划分）绝不允许。
    assert pm_players <= (train | val | test)


def test_splits_reproducible(splits):
    """重跑 build 必须得到与落盘版本完全相同的划分。"""
    rebuilt = build_splits(save=False)
    assert {k: sorted(v) for k, v in rebuilt.items()} == {
        k: sorted(v) for k, v in splits.items()
    }


def test_window_players_single_split(splits):
    """state 窗口表中的每个选手必须完整地落在某一个 split 内。"""
    if not STATE_WINDOWS_PARQUET.exists():
        pytest.skip("state_windows.parquet 尚未构建")
    w = pd.read_parquet(STATE_WINDOWS_PARQUET, columns=["player_id"])
    owner: dict[str, str] = {}
    for name, ids in splits.items():
        for pid in ids:
            owner[pid] = name
    window_players = w["player_id"].astype(str).unique()
    assert set(window_players) <= set(owner), "窗口表出现了划分之外的选手"


def test_scaler_fit_on_train_only(splits):
    """scaler 必须只用 train 选手：混入 val/test 后参数应发生变化。"""
    if not STATE_WINDOWS_PARQUET.exists():
        pytest.skip("state_windows.parquet 尚未构建")
    cfg = load_config()
    windows = pd.read_parquet(STATE_WINDOWS_PARQUET)
    scaler_train = fit_scaler(windows, splits, cfg)

    all_players = {"train": sorted(set().union(*map(set, splits.values())))}
    scaler_all = fit_scaler(windows, all_players, cfg)

    feats = feature_columns(windows)
    tour = windows["tour"].iloc[0]
    diffs = [
        abs(scaler_train[tour][c]["mean"] - scaler_all[tour][c]["mean"])
        for c in feats[:10]
    ]
    assert any(d > 1e-9 for d in diffs), "scaler 对 train/全量不敏感，疑似实现错误"

    # train 拟合的 scaler 用在 train 窗口上，每个 tour 内均值应 ≈0、std ≈1
    train_ids = set(splits["train"])
    from careertraj.state_windows import apply_scaler

    normed = apply_scaler(windows[windows.player_id.astype(str).isin(train_ids)], scaler_train)
    for t, g in normed.groupby("tour"):
        means = g[feats].mean().abs()
        assert (means < 0.02).all(), f"{t} 归一化后均值偏离 0: {means.max()}"


def test_no_player_overlaps_train_test_boundary(splits):
    """显式断言：任一选手 ID 不会跨 split（HANDOFF 点名的核心断言）。"""
    seen: dict[str, str] = {}
    for name in ("train", "val", "test"):
        for pid in splits[name]:
            assert pid not in seen, f"选手 {pid} 同时出现在 {seen[pid]} 和 {name}"
            seen[pid] = name
