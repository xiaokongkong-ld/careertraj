"""T2 窗口扫描的手工特征与 Elo 对照基线。

与 fig7_t5_finetune_v11 同比赛集、同掩码（ok_v9 & 窗口覆盖），逐窗口 N：
- hand(N)：A/B 赛前最近 N 场的胜率、压制力、对手强度（均值差）+ H2H(5) + 场地/级别 ctx，
  LogisticRegression，train<=2021 / test>=2023
- Elo：elo_diff 单特征 LogisticRegression（不随 N 变，重复列出仅便于同表读数）

输出 results/tables/fig7_t5_window_baselines.json
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, TABLES_DIR
from .fig7_t5 import H2H_COLS

log = logging.getLogger("fig7_t5_window_hand")
WINDOWS = [5, 10, 20, 30, 40, 50]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches_v2.parquet")
    for c in ("A", "B"):
        matches[c] = matches[c].astype(str)
    z = np.load(PROCESSED_DIR / "fig7_t5_cache_v2.npz", allow_pickle=True)
    h2h = pd.DataFrame(z["h2h"], columns=H2H_COLS).fillna(0.0).to_numpy()
    ok_v9 = np.load(PROCESSED_DIR / "fig7_t5_states_pretrain_v9_best.npz")["ok"]
    y = matches["A_won"].to_numpy()
    year = matches["date"].dt.year.to_numpy()
    ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(float)
    ctx["is_bo5"] = (matches["best_of"] == 5).astype(float)
    ctx = ctx.to_numpy()
    elo_d = matches["elo_diff"].to_numpy(dtype=float).reshape(-1, 1)

    # 窗口覆盖掩码：与微调脚本同源（n50 端点表，覆盖与窗口长度无关）
    wmeta = pd.read_parquet(
        PROCESSED_DIR / "fig7_t5_shortlook_windows_pretrain_v11_best_n50.parquet")
    wmeta["player_id"] = wmeta["player_id"].astype(str)
    ends = set(zip(wmeta["player_id"],
                   wmeta["end_career_match_no"].astype(int)))
    has = np.array([(a, int(ka) - 1) in ends and (b, int(kb) - 1) in ends
                    for a, ka, b, kb in zip(matches["A"], matches["kA"],
                                            matches["B"], matches["kB"])])

    # 逐球员滚动统计（全场次），按 (player, k-1) 取最近 N 场均值
    pm = pd.read_parquet(PROCESSED_DIR / "player_matches_v2.parquet",
                         columns=["player_id", "career_match_no", "won",
                                  "dominance_ratio", "opp_elo"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm = pm.sort_values(["player_id", "career_match_no"])
    by_player = {pid: (g["career_match_no"].to_numpy(),
                       g["won"].to_numpy(dtype=float),
                       g["dominance_ratio"].fillna(0).to_numpy(dtype=float),
                       g["opp_elo"].fillna(1500).to_numpy(dtype=float))
                 for pid, g in pm.groupby("player_id")}

    def roll(pid, k, n, arr_idx):
        """player 在第 k 场之前最近 n 场的 arr 均值；不足则取全部；无则 NaN。"""
        rec = by_player.get(pid)
        if rec is None:
            return np.nan
        ks, arrs = rec[0], rec[arr_idx]
        j = np.searchsorted(ks, k - 1, side="right")  # 不含第 k 场
        if j == 0:
            return np.nan
        seg = arrs[max(0, j - n):j]
        return float(seg.mean())

    mask = ok_v9 & has
    tr = mask & (year <= 2021)
    te = mask & (year >= 2023)
    log.info("mask train=%d test=%d", tr.sum(), te.sum())

    out = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "windows": {}}
    # Elo 基线（不随窗口变）
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(elo_d[tr], y[tr])
    p = clf.predict_proba(elo_d[te])[:, 1]
    out["elo"] = {"auc": float(roc_auc_score(y[te], p)),
                  "acc": float(accuracy_score(y[te], p > 0.5))}
    log.info("Elo AUC %.4f", out["elo"]["auc"])

    kA = matches["kA"].to_numpy(); kB = matches["kB"].to_numpy()
    AA = matches["A"].to_numpy(); BB = matches["B"].to_numpy()
    for n in WINDOWS:
        feats = np.full((len(matches), 3), np.nan)
        for i in range(len(matches)):
            fa = [roll(AA[i], kA[i], n, 1), roll(AA[i], kA[i], n, 2),
                  roll(AA[i], kA[i], n, 3)]
            fb = [roll(BB[i], kB[i], n, 1), roll(BB[i], kB[i], n, 2),
                  roll(BB[i], kB[i], n, 3)]
            if not (np.isnan(fa).any() or np.isnan(fb).any()):
                feats[i] = np.array(fa) - np.array(fb)
        m2 = mask & ~np.isnan(feats[:, 0])
        tr2 = m2 & (year <= 2021)
        te2 = m2 & (year >= 2023)
        F = np.hstack([feats, h2h, ctx])
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000))
        clf.fit(F[tr2], y[tr2])
        p = clf.predict_proba(F[te2])[:, 1]
        out["windows"][str(n)] = {
            "auc": float(roc_auc_score(y[te2], p)),
            "acc": float(accuracy_score(y[te2], p > 0.5)),
            "n_test": int(te2.sum())}
        log.info("hand N=%d AUC %.4f acc %.4f (n_test %d)", n,
                 out["windows"][str(n)]["auc"], out["windows"][str(n)]["acc"],
                 te2.sum())

    (TABLES_DIR / "fig7_t5_window_baselines.json").write_text(
        json.dumps(out, indent=1))
    log.info("saved fig7_t5_window_baselines.json")


if __name__ == "__main__":
    main()
