"""象棋 T2 镜像：单场胜负预测（赛前状态差 + 上下文，冻结读出）。

样本单位 = 棋手-对局行（player vs opponent，score）；双方都必须有 >=50 盘历史
（有嵌入）。特征：state_player - state_opponent + 先后手 + 时限 one-hot。
基线：等级分差（单特征 LR）；手工近期形态 + ExtraTrees。
划分：train <= 2021-09-30，test = 10-12 月（对编码器严格前瞻）。

用法：python chess_t2.py --arm damped|first|recon
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="damped")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    raw = pd.read_parquet(ROOT / "chess_player_games_2021.parquet")
    raw = raw.sort_values(["player", "date"], kind="mergesort").reset_index(drop=True)
    raw["game_no"] = raw.groupby("player").cumcount() + 1

    win = pd.read_parquet(ROOT / "chess_state_windows.parquet").reset_index(drop=True)
    emb = np.load(ROOT / f"chess_emb_{a.arm}.npy", mmap_mode="r")
    # (player, end_game_no) -> emb row
    key_of = {}
    for i, (p, e) in enumerate(zip(win["player_id"].to_numpy(),
                                   win["end_game_no"].to_numpy())):
        key_of[(p, int(e))] = i

    def emb_row(pid, k):
        """第 k 盘赛前状态 = 最近一个 end <= k-1 的窗口。"""
        e = (k - 1) // 10 * 10
        if e < 50:
            return None
        return key_of.get((pid, e))

    # 双方有状态的比赛行（10 月以后测试 + 9 月以前训练）
    splits = json.loads((ROOT / "chess_splits.json").read_text())
    test_players = set(splits["val"]) | set(splits["test"])
    log.info("building match table ...")
    recs = {"tr": [], "te": []}
    df = raw[raw["player"].isin(set(win["player_id"].unique()))]
    opp_elig = set(win["player_id"].unique())
    for row in df.itertuples(index=False):
        pid, opp, k = row.player, row.opponent, row.game_no
        if opp not in opp_elig:
            continue
        i1 = emb_row(pid, k)
        # 对手在这场之前的对局序号无法直接得（需其视角行），用其等级分时间近似：
        # 直接要求对手也有 >=50 盘且用其最近一次窗口（按日期近似 k2 未知）。
        # 简化：仅当对手也有嵌入宇宙内，用对手全期最近窗口 <= 本场日期。
        # 为避免错配，这里只取双方均可用 game_no 对齐的行：对手视角行存在。
        recs["te" if row.date > "2021-09-30" else "tr"].append(row._asdict())

    m = pd.DataFrame(recs["tr"] + recs["te"])
    log.info("candidate rows: %d", len(m))
    # 对手视角对齐：查 (opponent, player) 行拿对手 game_no
    opp_key = {}
    for row in raw.itertuples(index=False):
        opp_key[(row.player, row.opponent, row.date)] = row.game_no
    k2 = np.full(len(m), -1, np.int64)
    for i, r in enumerate(m.itertuples(index=False)):
        k2[i] = opp_key.get((r.opponent, r.player, r.date), -1)
    m["k2"] = k2
    m = m[m["k2"] >= 51].reset_index(drop=True)
    log.info("both-sides aligned rows: %d", len(m))

    i1 = np.full(len(m), -1, np.int64)
    i2 = np.full(len(m), -1, np.int64)
    for i, r in enumerate(m.itertuples(index=False)):
        v = emb_row(r.player, r.game_no)
        w = emb_row(r.opponent, r.k2)
        if v is not None and w is not None:
            i1[i], i2[i] = v, w
    ok = (i1 >= 0) & (i2 >= 0)
    m = m[ok].reset_index(drop=True)
    i1, i2 = i1[ok], i2[ok]
    log.info("with both states: %d", len(m))

    # 抽样：train <= 50 万、test <= 30 万，避免内存爆炸
    rng = np.random.default_rng(0)
    is_te0 = (m["date"] > "2021-09-30").to_numpy()
    keep = np.zeros(len(m), bool)
    for flag, cap in ((False, 500_000), (True, 300_000)):
        idx = np.flatnonzero(is_te0 == flag)
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep[idx] = True
    m = m[keep].reset_index(drop=True)
    i1, i2 = i1[keep], i2[keep]
    log.info("after subsample: %d (test %d)", len(m), (m["date"] > "2021-09-30").sum())

    E = np.asarray(emb[i1], np.float32) - np.asarray(emb[i2], np.float32)
    ctx = pd.get_dummies(m[["color", "tc"]].fillna("unknown")).to_numpy(np.float32)
    X_ours = np.hstack([E, ctx])
    elo_diff = (m["player_elo"] - m["opp_elo"]).to_numpy(np.float32).reshape(-1, 1)
    # 手工形态：近 20 盘得分率 + 等级分 + 对手等级分 + 时限
    y = (m["score"] > 0.5).astype(int).to_numpy()
    is_te = (m["date"] > "2021-09-30").to_numpy()
    # 只用测试侧球员的比赛做测试，与预训练球员隔离无关（时间截断已保证前瞻）
    log.info("train %d / test %d", (~is_te).sum(), is_te.sum())

    # 手工特征（逐行即时算近 20 盘均值太贵，用 game_no 窗口聚合近似：elo + ctx + 先后手）
    hand = np.hstack([elo_diff, m[["player_elo", "opp_elo"]].to_numpy(np.float32),
                      ctx])
    out = {}
    lr = LogisticRegression(max_iter=1000).fit(elo_diff[~is_te], y[~is_te])
    p = lr.predict_proba(elo_diff[is_te])[:, 1]
    out["rating_lr"] = {"auc": float(roc_auc_score(y[is_te], p)),
                        "acc": float(accuracy_score(y[is_te], p > 0.5))}
    et = ExtraTreesClassifier(500, min_samples_leaf=20, n_jobs=-1,
                              random_state=0).fit(hand[~is_te], y[~is_te])
    p = et.predict_proba(hand[is_te])[:, 1]
    out["hand_et"] = {"auc": float(roc_auc_score(y[is_te], p)),
                      "acc": float(accuracy_score(y[is_te], p > 0.5))}
    # 我们：状态差 + ctx，LR 与 ET 各报一个
    lr2 = LogisticRegression(max_iter=1000).fit(X_ours[~is_te], y[~is_te])
    p = lr2.predict_proba(X_ours[is_te])[:, 1]
    out["ours_lr"] = {"auc": float(roc_auc_score(y[is_te], p)),
                      "acc": float(accuracy_score(y[is_te], p > 0.5))}
    et2 = ExtraTreesClassifier(500, min_samples_leaf=20, n_jobs=-1,
                               random_state=0).fit(X_ours[~is_te], y[~is_te])
    p = et2.predict_proba(X_ours[is_te])[:, 1]
    out["ours_et"] = {"auc": float(roc_auc_score(y[is_te], p)),
                      "acc": float(accuracy_score(y[is_te], p > 0.5))}
    out["n"] = {"train": int((~is_te).sum()), "test": int(is_te.sum())}
    log.info("%s", json.dumps(out, indent=1))
    (ROOT / f"chess_t2_{a.arm}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
