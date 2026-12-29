"""GBDT 对比基线（XGBoost / LightGBM）——回应"试过 GBDT 吗"的审稿质疑。

覆盖三个任务，全部复用既有协议的同队列、同划分、同指标：
  T1 分类：前 50 场手工 82 维 -> Top-20/Top-10（3x5 分层 CV，pooled OOF hard AUC）
  T1 回归：前 50 场手工 82 维 -> log(best_rank)（3x5 CV，R²/PCC/MedAE-rank）
  T5     ：单场预测 elo+surfelo+h2h+ctx（train<=2021 / test>=2023，hard AUC + acc）

用法：python -m careertraj.experiments.fig6_t1_gbdt
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier, XGBRegressor

from ..paths import PROCESSED_DIR, RESULTS_DIR
from .fig6_t1 import build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset
from .fig7_t5 import H2H_COLS
from .fig7_t5_finetune import surface_elo_diff

log = logging.getLogger("fig6_t1_gbdt")

CLF = {
    "xgboost": lambda seed: XGBClassifier(
        n_estimators=800, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        n_jobs=-1, random_state=seed),
    "lightgbm": lambda seed: LGBMClassifier(
        n_estimators=800, max_depth=-1, num_leaves=63, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed,
        verbose=-1),
}
REG = {
    "xgboost": lambda seed: XGBRegressor(
        n_estimators=800, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        n_jobs=-1, random_state=seed),
    "lightgbm": lambda seed: LGBMRegressor(
        n_estimators=800, max_depth=-1, num_leaves=63, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed,
        verbose=-1),
}


def t1_classification() -> dict:
    data = PlayerWindowDataset(60, window_end=50, max_windows=7,
                               windows_name="state_windows_2005_v2.parquet")
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]
    hand = build_handcrafted("state_windows_2005_v2.parquet", window_end=50)
    hand.index = hand.index.astype(str)
    common = [p for p in players if p in hand.index]
    X = np.nan_to_num(hand.loc[common].to_numpy(dtype="float64"), nan=0.0)
    log.info("T1-clf cohort: %d", len(common))

    out = {"n_players": len(common), "models": {}}
    best_rank = lab.loc[common, "best_rank"].to_numpy()
    for T in (5, 10, 20, 50, 100):
        y = (best_rank <= T).astype(int)
        for mname, mk in CLF.items():
            oof = np.zeros(len(common)); cnt = np.zeros(len(common), dtype=int)
            rng = np.random.default_rng(42)
            for r in range(3):
                skf = StratifiedKFold(5, shuffle=True,
                                      random_state=int(rng.integers(0, 2**31 - 1)))
                for tr, te in skf.split(X, y):
                    m = mk(int(rng.integers(0, 2**31 - 1)))
                    m.fit(X[tr], y[tr])
                    oof[te] += m.predict_proba(X[te])[:, 1]; cnt[te] += 1
            p = oof / cnt
            auc = float(roc_auc_score(y, p))
            out["models"].setdefault(mname, {})[f"top{T}"] = {"auc": auc}
            log.info("== T1-clf %s top%d hand AUC %.4f ==", mname, T, auc)
            np.save(RESULTS_DIR / "tables" / f"fig6_t1_gbdt_oof_{mname}_top{T}_w50.npy", p)
    return out


def t1_regression() -> dict:
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")]
    hand = build_handcrafted("state_windows_2005_v2.parquet", window_end=50)
    hand.index = hand.index.astype(str)
    players = [p for p in cohort.index if p in hand.index]
    X = np.nan_to_num(hand.loc[players].to_numpy(dtype="float64"), nan=0.0)
    y = np.log(lab.loc[players, "best_rank"].to_numpy(dtype=float))
    best_rank = lab.loc[players, "best_rank"].to_numpy(dtype=float)
    strata = pd.qcut(y, 10, labels=False, duplicates="drop")
    log.info("T1-reg cohort: %d", len(players))

    out = {"n_players": len(players), "models": {}}
    for mname, mk in REG.items():
        oof = np.zeros(len(players)); cnt = np.zeros(len(players), dtype=int)
        rng = np.random.default_rng(42)
        for r in range(3):
            skf = StratifiedKFold(5, shuffle=True,
                                  random_state=int(rng.integers(0, 2**31 - 1)))
            for tr, te in skf.split(np.zeros(len(players)), strata):
                m = mk(int(rng.integers(0, 2**31 - 1)))
                m.fit(X[tr], y[tr])
                oof[te] += m.predict(X[te]); cnt[te] += 1
        p = oof / cnt
        res = {
            "r2_log": float(r2_score(y, p)),
            "pcc": float(pearsonr(y, p).statistic),
            "mae_log": float(mean_absolute_error(y, p)),
            "medae_rank": float(np.median(np.abs(np.exp(p) - best_rank))),
        }
        out["models"][mname] = res
        log.info("== T1-reg %-9s R2 %.4f | PCC %.4f | MedAE %.1f ==",
                 mname, res["r2_log"], res["pcc"], res["medae_rank"])
        np.save(RESULTS_DIR / "tables" / f"fig6_t1_gbdt_reg_oof_{mname}_w50.npy", p)
    return out


def t5_match() -> dict:
    matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches.parquet")
    z = np.load(PROCESSED_DIR / "fig7_t5_cache.npz", allow_pickle=True)
    h2h = pd.DataFrame(z["h2h"], columns=H2H_COLS).fillna(0.0).to_numpy()
    ok = np.load(PROCESSED_DIR / "fig7_t5_states.npz")["ok"]
    y = matches["A_won"].to_numpy()
    year = matches["date"].dt.year.to_numpy()
    tr = ok & (year <= 2021)
    te = ok & (year >= 2023)
    elo = matches[["elo_diff"]].to_numpy()
    surf = surface_elo_diff(matches)[:, None]
    ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(float)
    ctx["is_bo5"] = (matches["best_of"] == 5).astype(float)
    F = np.hstack([elo, surf, h2h, ctx.to_numpy()])
    log.info("T5: train %d / test %d, features %d", tr.sum(), te.sum(), F.shape[1])

    out = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "models": {}}
    for mname, mk in CLF.items():
        m = mk(42)
        m.fit(F[tr], y[tr])
        p = m.predict_proba(F[te])[:, 1]
        auc = float(roc_auc_score(y[te], p))
        acc = float(accuracy_score(y[te], p > 0.5))
        out["models"][mname] = {"auc": auc, "acc": acc}
        log.info("== T5 %-9s hard AUC %.4f | acc %.4f ==", mname, auc, acc)
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["t1c", "t1r", "t5"],
                    choices=["t1c", "t1r", "t5"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    results = {}
    if "t1c" in args.tasks:
        results["t1_classification"] = t1_classification()
    if "t1r" in args.tasks:
        results["t1_regression"] = t1_regression()
    if "t5" in args.tasks:
        results["t5_match"] = t5_match()
    out = RESULTS_DIR / "tables" / "fig6_t1_gbdt_topn_w50.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved %s", out)
    print(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
