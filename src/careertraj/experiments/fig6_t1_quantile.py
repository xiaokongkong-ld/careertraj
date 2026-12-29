"""T1-Q｜生涯最高排名的分位数回归 + 截点扫描。

任务：cutoff ∈ {20,30,40,50,75,100} 场 -> log(best_rank) 的分位数 (0.1/0.5/0.9)。
同 A 队列（2005-2016 出道、>=60 场），3x5 分层 CV，pooled OOF。
特征组：embed_v9（窗口 end<=cutoff 池化）、hand（手工同口径）、v9+hand、elo 轨迹。
模型：HistGradientBoosting quantile（同头公平比较）。
指标：q50 的 R2/PCC/MedAE；pinball(q10/q50/q90)；80% 区间覆盖率与宽度（排名空间）。
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold

from ..paths import PROCESSED_DIR, RESULTS_DIR
from ..state_windows import feature_columns
from .fig6_t1 import build_labels

log = logging.getLogger("fig6_t1_quantile")

CUTOFFS = (20, 30, 40, 50, 75, 100)
QUANTILES = (0.1, 0.5, 0.9)


def build_cutoff_features(cutoff: int, meta: pd.DataFrame, X: np.ndarray,
                          win: pd.DataFrame, feats: list[str],
                          pm: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """每截点的四组特征（选手级）。"""
    m = meta[meta["end_career_match_no"] <= cutoff]
    emb = {}
    for pid, g in m.groupby("player_id"):
        emb[pid] = X[g["row"].to_numpy()].mean(axis=0)
    emb = pd.DataFrame.from_dict(emb, orient="index")

    w = win[win["end_career_match_no"] <= cutoff]
    hand = w.groupby("player_id")[feats].mean()

    d = pm[pm["career_match_no"] <= cutoff]
    g = d.groupby("player_id")["elo"]
    elo = pd.DataFrame({
        "elo_last": g.last(), "elo_max": g.max(), "elo_mean": g.mean(),
    })
    slopes = {}
    for pid, gp in d.groupby("player_id"):
        e = gp.sort_values("career_match_no")["elo"].to_numpy()
        slopes[pid] = np.polyfit(np.arange(len(e)), e, 1)[0] if len(e) >= 3 else np.nan
    elo["elo_slope"] = pd.Series(slopes)
    return {"embed_v9": emb, "hand": hand, "elo": elo}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-tag", default="pretrain_v9_best_2005_v2")
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(42)

    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")]

    X = np.asarray(np.load(PROCESSED_DIR / f"embeddings_{args.emb_tag}.npy",
                           mmap_mode="r"), dtype="float64")
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{args.emb_tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    meta["row"] = np.arange(len(meta))
    meta = meta.sort_values(["player_id", "end_career_match_no"])

    win = pd.read_parquet(PROCESSED_DIR / args.windows_name)
    feats = feature_columns(win)
    win["player_id"] = win["player_id"].astype(str)

    pm = pd.read_parquet(PROCESSED_DIR / "player_matches_v2.parquet",
                         columns=["player_id", "career_match_no", "elo"])
    pm["player_id"] = pm["player_id"].astype(str)

    # 固定队列：所有截点都有特征的选手
    feat_by_cut = {}
    valid = set(cohort.index)
    for c in CUTOFFS:
        F = build_cutoff_features(c, meta, X, win, feats, pm)
        feat_by_cut[c] = F
        for df in F.values():
            valid &= set(df.index)
    players = sorted(valid)
    log.info("cohort with features at all cutoffs: %d", len(players))

    y = np.log(lab.loc[players, "best_rank"].to_numpy(dtype=float))
    best_rank = lab.loc[players, "best_rank"].to_numpy(dtype=float)
    strata = pd.qcut(y, 10, labels=False, duplicates="drop")

    results = {"n_players": len(players), "target": "log(best_rank)",
               "quantiles": QUANTILES, "cutoffs": {}}
    for c in CUTOFFS:
        F = feat_by_cut[c]
        Xs = {"embed_v9": F["embed_v9"].loc[players].to_numpy(dtype="float64"),
              "hand": np.nan_to_num(F["hand"].loc[players].to_numpy(dtype="float64"), nan=0.0),
              "elo": np.nan_to_num(F["elo"].loc[players].to_numpy(dtype="float64"), nan=0.0)}
        Xs["v9+hand"] = np.hstack([Xs["embed_v9"], Xs["hand"]])

        oof = {(name, q): np.zeros(len(players)) for name in Xs for q in QUANTILES}
        cnt = np.zeros(len(players), dtype=int)
        for r in range(args.repeats):
            skf = StratifiedKFold(args.folds, shuffle=True,
                                  random_state=int(rng.integers(0, 2**31 - 1)))
            for fold, (tr, te) in enumerate(skf.split(np.zeros(len(players)), strata)):
                cnt[te] += 1
                for name, Xf in Xs.items():
                    for q in QUANTILES:
                        t0 = time.time()
                        m = HistGradientBoostingRegressor(
                            loss="quantile", quantile=q, max_iter=args.max_iter,
                            early_stopping=False, random_state=fold)
                        m.fit(Xf[tr], y[tr])
                        oof[(name, q)][te] += m.predict(Xf[te])
                        log.info("c%d r%d f%d %-10s q%.1f %.0fs", c, r, fold, name, q,
                                 time.time() - t0)

        results["cutoffs"][str(c)] = {}
        for name in Xs:
            p50 = oof[(name, 0.5)] / cnt
            p10 = oof[(name, 0.1)] / cnt
            p90 = oof[(name, 0.9)] / cnt
            lo, hi = np.minimum(p10, p90), np.maximum(p10, p90)
            cover = float(np.mean((y >= lo) & (y <= hi)))
            width = float(np.median(np.exp(hi) - np.exp(lo)))
            pin = {f"pinball_q{int(q*10)}": float(np.mean(
                np.maximum(q * (y - (oof[(name, q)] / cnt)),
                           (q - 1) * (y - (oof[(name, q)] / cnt))))) for q in QUANTILES}
            res = {"r2_log": float(r2_score(y, p50)),
                   "pcc": float(pearsonr(y, p50).statistic),
                   "spearman": float(spearmanr(y, p50).statistic),
                   "mae_log": float(mean_absolute_error(y, p50)),
                   "medae_rank": float(np.median(np.abs(np.exp(p50) - best_rank))),
                   "cover80": cover, "width80_med": width, **pin}
            results["cutoffs"][str(c)][name] = res
            log.info("== cutoff %d %-10s R2 %.4f PCC %.4f MedAE %.1f cover80 %.3f width %.0f",
                     c, name, res["r2_log"], res["pcc"], res["medae_rank"],
                     cover, width)
            np.save(RESULTS_DIR / "tables" /
                    f"fig6_t1q_{args.tag}_c{c}_oof_{name.replace('+', '_')}_q50.npy", p50)

    out = RESULTS_DIR / "tables" / f"fig6_t1_quantile_{args.tag}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
