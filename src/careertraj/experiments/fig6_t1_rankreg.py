"""T1-REG｜生涯最高排名回归（T1 的回归版）。

任务：生涯前 50 场（前 7 个 state 窗口）-> log(生涯最佳排名) 回归。
与 fig6_t1 / fig6_t1_et_v2 完全同队列：2005-2016 职业出道、>=60 场、>=3 窗口，
3x5 选手级重复分层 CV（按 log-rank 十分位分层），pooled OOF 评估。

特征组：
  embed_v9 / embed_v8 : 基座冻结嵌入，前 7 窗 mean pooling
  hand                : 手工 state signature 前 7 窗均值（82 维）
  elo                 : Elo 轨迹特征（10/20/30/40/50 场端点 + 斜率 + 峰值）

指标：Spearman ρ（头条）、R²（log 空间）、MAE-log（log 空间平均绝对误差）、
      MedAE-rank（排名空间中位绝对误差）。

用法：
  python -m careertraj.experiments.fig6_t1_rankreg \
      --emb-tags pretrain_v9_best_2005_v2 pretrain_v8_best_2005_v2
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, RESULTS_DIR
from .fig6_t1 import build_features, build_handcrafted, build_labels

log = logging.getLogger("fig6_t1_rankreg")


def load_emb(tag: str) -> tuple[np.ndarray, pd.DataFrame]:
    X = np.load(PROCESSED_DIR / f"embeddings_{tag}.npy", mmap_mode="r")
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    return X, meta.reset_index(drop=True)


def fit_predict_reg(Xtr, ytr, Xte, kind: str, seed: int):
    if kind == "ridge":
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
        sc = StandardScaler().fit(Xtr)
        m = Ridge(alpha=1.0, random_state=seed)
        m.fit(sc.transform(Xtr), ytr)
        return m.predict(sc.transform(Xte))
    if kind == "et":
        m = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=5,
                                n_jobs=-1, random_state=seed)
        m.fit(np.nan_to_num(Xtr, nan=0.0), ytr)
        return m.predict(np.nan_to_num(Xte, nan=0.0))
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-tags", nargs="+",
                    default=["pretrain_v9_best_2005_v2"])
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--concat", action="store_true",
                    help="追加 v9嵌入+手工 拼接特征组")
    ap.add_argument("--et-features", nargs="+",
                    default=["hand", "elo", "embed"],
                    help="哪些特征组跑 ExtraTrees（embed=所有嵌入组）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(42)

    # ---- 队列：与分类版 T1 完全一致 ----
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")]

    feat_sets: dict[str, pd.DataFrame] = {}
    for tag in args.emb_tags:
        short = "embed_" + tag.split("_")[1]  # pretrain_v9_... -> embed_v9
        X, meta = load_emb(tag)
        emb = build_features(meta, np.asarray(X), pool="mean")
        emb.index = emb.index.astype(str)
        feat_sets[short] = emb
        log.info("%s: %d players pooled", short, len(emb))

    hand = build_handcrafted(args.windows_name)
    hand.index = hand.index.astype(str)
    feat_sets["hand"] = hand

    elo_cols = [c for c in lab.columns if c.startswith("elo_")]
    feat_sets["elo"] = lab[elo_cols]

    common = cohort.index
    for F in feat_sets.values():
        common = common.intersection(F.index)
    # 至少 3 窗口（build_features 已过滤）；hand/elo 全量
    players = list(common)
    log.info("cohort players (all features): %d", len(players))

    y = np.log(lab.loc[players, "best_rank"].to_numpy(dtype=float))
    best_rank = lab.loc[players, "best_rank"].to_numpy(dtype=float)
    log.info("best_rank: median %.0f, p10 %.0f, p90 %.0f",
             np.median(best_rank), np.percentile(best_rank, 10),
             np.percentile(best_rank, 90))

    # 分层：log-rank 十分位
    strata = pd.qcut(y, 10, labels=False, duplicates="drop")

    jobs = []  # (name, feature_key, kind)
    for name in feat_sets:
        if name.startswith("embed"):
            jobs.append((f"{name}+ridge", name, "ridge"))
            if "embed" in args.et_features:
                jobs.append((f"{name}+et", name, "et"))
        elif name == "hand" and "hand" in args.et_features:
            jobs.append(("hand+et", name, "et"))
        elif name == "elo":
            jobs.append(("elo+ridge", name, "ridge"))
            if "elo" in args.et_features:
                jobs.append(("elo+et", name, "et"))

    Xs = {k: F.loc[players].to_numpy(dtype="float64") for k, F in feat_sets.items()}
    if args.concat and "embed_v9" in Xs and "hand" in Xs:
        Xs["v9+hand"] = np.hstack([Xs["embed_v9"], Xs["hand"]])
        jobs.append(("v9+hand+et", "v9+hand", "et"))
        jobs.append(("v9+hand+ridge", "v9+hand", "ridge"))
    oof = {j[0]: np.zeros(len(players)) for j in jobs}
    cnt = np.zeros(len(players), dtype=int)
    for r in range(args.repeats):
        skf = StratifiedKFold(args.folds, shuffle=True,
                              random_state=int(rng.integers(0, 2**31 - 1)))
        for fold, (tr, te) in enumerate(skf.split(np.zeros(len(players)), strata)):
            cnt[te] += 1
            for jname, fkey, kind in jobs:
                t0 = time.time()
                p = fit_predict_reg(Xs[fkey][tr], y[tr], Xs[fkey][te], kind,
                                    seed=int(rng.integers(0, 2**31 - 1)))
                oof[jname][te] += p
                log.info("r%d f%d %-18s %.0fs", r, fold, jname, time.time() - t0)

    results = {"n_players": len(players), "target": "log(best_rank)",
               "protocol": f"{args.repeats}x{args.folds} stratified CV, pooled OOF",
               "models": {}}
    for jname, _, _ in jobs:
        p = oof[jname] / cnt
        rho = float(spearmanr(y, p).statistic)
        pcc = float(pearsonr(y, p).statistic)
        r2 = float(r2_score(y, p))
        mae_log = float(mean_absolute_error(y, p))
        medae_rank = float(np.median(np.abs(np.exp(p) - best_rank)))
        # 排名位数（数量级）桶：1-9 / 10-99 / 100-999 / 1000+
        def digits(r):
            return np.clip(np.floor(np.log10(np.maximum(r, 1))), 0, 3)
        bt = digits(best_rank); bp = digits(np.exp(p))
        results["models"][jname] = {
            "spearman": rho, "pcc": pcc, "r2_log": r2, "mae_log": mae_log,
            "medae_rank": medae_rank,
            "digit_acc": float((bt == bp).mean()),
            "digit_mae": float(np.abs(bt - bp).mean()),
            "digit_within1": float((np.abs(bt - bp) <= 1).mean()),
        }
        log.info("== %-18s Spearman %.4f | PCC %.4f | R2(log) %.4f | MAE(log) %.4f | MedAE(rank) %.1f",
                 jname, rho, pcc, r2, mae_log, medae_rank)
        np.save(RESULTS_DIR / "tables" / f"fig6_t1_rankreg_{args.tag}_oof_{jname.replace('+', '_')}.npy", p)

    out = RESULTS_DIR / "tables" / f"fig6_t1_rankreg_{args.tag}.json"
    np.save(RESULTS_DIR / "tables" / f"fig6_t1_rankreg_{args.tag}_players.npy",
            np.array(players))
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved %s", out)
    print(json.dumps(results["models"], indent=1))


if __name__ == "__main__":
    main()
