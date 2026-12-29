"""象棋 T1 镜像：TabDPT / TabICL 表格基座模型基线（与 chess_t1.json 完全同队列同划分）。

协议：前 50 盘手工特征 -> 2021 年 10-12 月是否达到等级分里程碑（2500/2600/2700）；
train 划分训练，val+test 评估（与 chess_embed.py cmd_t1 一致）。
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from chess_embed import _hand_features, load_store, ROOT, log

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main() -> None:
    df, num, surf, tier, prange = load_store()
    win = pd.read_parquet(ROOT / "chess_state_windows.parquet").reset_index(drop=True)
    raw = pd.read_parquet(ROOT / "chess_player_games_2021.parquet")
    raw = raw.sort_values(["player", "date"], kind="mergesort")
    splits = json.loads((ROOT / "chess_splits.json").read_text())

    first50 = win[win["end_game_no"] == 50].set_index("player_id")
    rows = []
    for pid, g in raw.groupby("player", sort=False):
        if pid not in first50.index:
            continue
        if first50.loc[pid, "end_date"] > "2021-09-30":
            continue
        fut = g[g["date"] > "2021-09-30"]
        if len(fut) < 5:
            continue
        rows.append((pid, fut["player_elo"].max()))
    lab = pd.DataFrame(rows, columns=["player", "peak_elo"]).set_index("player")

    idx_in_win = {p: i for i, p in enumerate(win["player_id"])}
    pids, peaks = [], []
    for pid, peak in lab["peak_elo"].items():
        wrow = first50.loc[pid]
        if int(wrow["end_game_no"]) != 50:
            continue
        pids.append(pid); peaks.append(peak)
    peaks = np.array(peaks)
    log.info("cohort: %d", len(pids))

    H = []
    for pid in pids:
        lo, _ = prange[pid]
        H.append(_hand_features(pd.DataFrame({
            "score": num[lo:lo + 50, 0], "player_elo": num[lo:lo + 50, 1],
            "elo_diff": num[lo:lo + 50, 3], "days_gap": num[lo:lo + 50, 4],
            "color_idx": tier[lo:lo + 50], "tc_idx": surf[lo:lo + 50]})))
    X = np.nan_to_num(np.array(H, dtype="float64"), nan=0.0)

    split_of = {p: s for s in ("train", "val", "test") for p in splits[s]}
    tr = np.array([split_of[p] == "train" for p in pids])
    te = ~tr
    log.info("train %d / eval %d", tr.sum(), te.sum())

    from sklearn.metrics import roc_auc_score
    from tabdpt import TabDPTClassifier
    from tabicl import TabICLClassifier
    makers = {
        "tabdpt": lambda: TabDPTClassifier(compile=False, use_flash=False),
        "tabicl": lambda: TabICLClassifier(),
    }

    out = {}
    for thr in (2500, 2600, 2700):
        y = (peaks >= thr).astype(int)
        r = {"n": int(len(y)), "n_pos": int(y.sum())}
        for name, mk in makers.items():
            t0 = time.time()
            m = mk()
            m.fit(X[tr], y[tr])
            auc = float(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
            r[name] = auc
            log.info("== thr=%d %-8s AUC %.4f (%.0fs) ==", thr, name, auc, time.time() - t0)
        out[str(thr)] = r

    (ROOT / "chess_t1_tabfm.json").write_text(json.dumps(out, indent=1))
    log.info("saved %s", ROOT / "chess_t1_tabfm.json")


if __name__ == "__main__":
    main()
