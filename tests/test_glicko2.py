"""Glicko-2 基线 sanity 测试。"""
from __future__ import annotations

import pandas as pd
import pytest

from careertraj.glicko2 import G2_PARQUET

DJOKOVIC = 104925  # Sackmann player_id


@pytest.fixture(scope="module")
def g2() -> pd.DataFrame:
    if not G2_PARQUET.exists():
        pytest.skip("glicko2.parquet 尚未生成")
    return pd.read_parquet(G2_PARQUET)


def test_ratings_finite_and_reasonable(g2):
    assert g2[["w_g2", "l_g2", "w_g2_rd", "l_g2_rd", "g2_prob"]].notna().all().all()
    assert g2["w_g2"].between(500, 3000).all()
    assert (g2["w_g2_rd"] > 0).all() and (g2["w_g2_rd"] < 500).all()
    assert g2["g2_prob"].between(0, 1).all()


def test_pre_match_snapshot(g2):
    """同选手的两场之间评分必须变化（赛后更新生效）。"""
    dj = g2[(g2.winner_id == DJOKOVIC) | (g2.loser_id == DJOKOVIC)].head(30)
    assert len(dj) > 5, "样本内应有足够 Djokovic 比赛"
    ratings = [
        r.w_g2 if r.winner_id == DJOKOVIC else r.l_g2 for r in dj.itertuples()
    ]
    assert len(set(ratings)) > 1, "评分逐场冻结，疑似更新未生效"


def test_known_peaks(g2):
    """顶尖选手峰值评分应显著高于中位数选手（粗 sanity）。"""
    dj = g2[(g2.winner_id == DJOKOVIC) | (g2.loser_id == DJOKOVIC)]
    dj_peak = max(
        dj.loc[dj.winner_id == DJOKOVIC, "w_g2"].max(),
        dj.loc[dj.loser_id == DJOKOVIC, "l_g2"].max(),
    )
    assert dj_peak > 2100, f"Djokovic 峰值 {dj_peak:.0f} 异常偏低"
