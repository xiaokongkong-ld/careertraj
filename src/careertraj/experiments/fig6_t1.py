"""Fig 6 / T1｜生涯结局预测 + forecast-encompassing（全文最硬的统计关）。

任务（HANDOFF §7-T1）：生涯前 50 场 -> Top-20 / Top-10 达成（二分类）。
特征组：
  embed  : v2 基座前 7 个窗口（end_cmn<=50）嵌入池化（默认 mean pooling）
  elo    : Elo 轨迹特征（10/20/30/40/50 场端点 + 斜率 + 峰值）
  rank   : 排名轨迹特征（同上）
  hand   : 手工 state signature 前 7 窗均值（82 维）
探针：StandardScaler + LogisticRegression（与 HANDOFF 探针同口径）。

评估：
  split  : 预训练 player-level 8:1:1 的 test split（样本少，仅留档）；
  cv     : 选手级重复分层 K 折 cross-fitting，全部选手 out-of-fold 预测求均值，
           在 pooled OOF 上做配对 bootstrap 与 encompassing（主口径）。
附加分析：early-Elo 分层 AUC 与 Elo+出道年最近邻匹配 AUC——回答
“在早期成绩相近的人里，嵌入还能分出谁最终突围”。

用法：
  python -m careertraj.experiments.fig6_t1 --eval-mode cv --pool mean --cv-repeats 20 --n-boot 2000
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ..paths import PLAYER_MATCHES_PARQUET, STATE_WINDOWS_PARQUET, TABLES_DIR
from ..split import load_splits
from ..state_windows import feature_columns
from .common import load_embedding_frame

log = logging.getLogger("fig6_t1")


def build_labels() -> pd.DataFrame:
    """选手级标签：Top-20 / Top-10 达成 + 生涯前 50 场轨迹特征。"""
    pm = pd.read_parquet(
        PLAYER_MATCHES_PARQUET,
        columns=["player_id", "career_match_no", "rank", "elo", "date", "age"],
    )
    pm = pm.sort_values(["player_id", "career_match_no"])
    g = pm.groupby("player_id")
    lab = pd.DataFrame({
        "n_matches": g.size(),
        "best_rank": g["rank"].min(),
        "first_match_date": g["date"].min(),
        "last_match_date": g["date"].max(),
    })
    lab["top20"] = (lab["best_rank"] <= 20).astype(int)
    lab["top10"] = (lab["best_rank"] <= 10).astype(int)

    # 轨迹特征：10/20/30/40/50 场端点 + 斜率 + 峰值（只用前 50 场，防泄漏）
    def traj(df: pd.DataFrame, col: str) -> pd.DataFrame:
        first50 = df[df["career_match_no"] <= 50]
        piv = first50.pivot_table(index="player_id", columns="career_match_no",
                                  values=col, aggfunc="first")
        out = pd.DataFrame(index=piv.index)
        for n in (10, 20, 30, 40, 50):
            if n in piv.columns:
                out[f"{col}_at{n}"] = piv[n]
        xs = piv.columns.to_numpy(dtype="float64")
        out[f"{col}_slope"] = piv.apply(
            lambda r: np.polyfit(xs[~r.isna()], r.dropna(), 1)[0]
            if r.notna().sum() >= 3 else np.nan, axis=1)
        out[f"{col}_max50"] = piv.max(axis=1)
        return out

    lab = lab.join(traj(pm, "elo")).join(traj(pm, "rank"))
    return lab


def build_features(meta: pd.DataFrame, X: np.ndarray, pool: str = "mean",
                   window_end: int | None = None) -> pd.DataFrame:
    """前 7 个窗口嵌入的选手级池化。window_end 不为 None 时先只保留
    end_career_match_no <= window_end 的窗口（严格的生涯早期截止）。"""
    m = meta.assign(row=np.arange(len(meta)))
    if window_end is not None:
        m = m[m["end_career_match_no"] <= window_end]
    m = m.sort_values(["player_id", "end_career_match_no"]).groupby("player_id").head(7)
    rows = {}
    for pid, gdf in m.groupby("player_id"):
        if len(gdf) < 3:  # 至少 3 个窗口才算有早期轨迹
            continue
        E = X[gdf["row"].to_numpy()]
        x = np.arange(len(E), dtype=float)
        slope = np.polyfit(x, E, 1)[0] if len(E) >= 2 else np.zeros(E.shape[1])
        parts = {
            "mean": [E.mean(axis=0)],
            "meanstd": [E.mean(axis=0), E.std(axis=0)],
            "rich": [E.mean(axis=0), E.std(axis=0), E.max(axis=0), E.min(axis=0),
                     E[0], E[-1], slope],
        }[pool]
        rows[pid] = np.concatenate(parts)
    return pd.DataFrame.from_dict(rows, orient="index")


def build_handcrafted(windows_name: str = "state_windows_2005.parquet",
                      window_end: int | None = None) -> pd.DataFrame:
    win = pd.read_parquet(STATE_WINDOWS_PARQUET.with_name(windows_name))
    if window_end is not None:
        win = win[win["end_career_match_no"] <= window_end]
    feats = feature_columns(win)
    win = win.sort_values(["player_id", "end_career_match_no"]).groupby("player_id").head(7)
    return win.groupby("player_id")[feats].mean()


def fit_predict(Xtr, ytr, Xte, seed: int = 0):
    """train 内中位数填补 + StandardScaler + LogisticRegression，返回验证集概率。"""
    if len(np.unique(ytr)) < 2:
        return None
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def probe_auc(Xtr, ytr, Xte, yte, seed: int = 0):
    p = fit_predict(Xtr, ytr, Xte, seed=seed)
    if p is None or len(np.unique(yte)) < 2:
        return np.nan, p
    return float(roc_auc_score(yte, p)), p


def paired_bootstrap_auc_diff(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray,
                              rng: np.random.Generator, n_boot: int) -> dict:
    """p_a - p_b 的选手级配对 bootstrap AUC 差。"""
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    diffs = np.asarray(diffs, dtype=float)
    return {
        "n_boot_used": int(len(diffs)),
        "mean": float(diffs.mean()),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_one_sided": float((diffs <= 0).mean()),
        "pass_2pp": bool(diffs.mean() >= 0.02 and (diffs <= 0).mean() < 0.05),
    }


def encompassing_test(y: np.ndarray, p_base: np.ndarray, p_embed: np.ndarray,
                      rng: np.random.Generator, n_boot: int) -> dict:
    """logistic encompassing：y ~ logit(p_base) + logit(p_embed)，检验嵌入系数 > 0。"""
    Z = np.clip(np.stack([p_base, p_embed], axis=1), 1e-6, 1 - 1e-6)
    Z = np.log(Z / (1 - Z))
    coefs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        clf = LogisticRegression(max_iter=3000, C=1.0)
        clf.fit(Z[idx], y[idx])
        coefs.append(clf.coef_[0, 1])
    coefs = np.asarray(coefs, dtype=float)
    return {
        "n_boot_used": int(len(coefs)),
        "embed_coef_mean": float(coefs.mean()),
        "ci95": [float(np.percentile(coefs, 2.5)), float(np.percentile(coefs, 97.5))],
        "significant": bool(np.percentile(coefs, 2.5) > 0),
    }


def stratified_auc(y: np.ndarray, p: np.ndarray, strata: np.ndarray) -> dict:
    """按 strata 计算 AUC 后按样本量加权（跳过单类层）。"""
    aucs, ns = [], []
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
        ns.append(len(idx))
    w = np.asarray(ns, dtype=float)
    return {"weighted": float(np.average(aucs, weights=w)), "n_strata": int(len(ns)),
            "per_stratum": [float(a) for a in aucs]}


def matched_indices(y: np.ndarray, elo50: np.ndarray, debut_year: np.ndarray,
                    n_neg_per_pos: int = 5) -> np.ndarray:
    """每个正样本匹配 n 个 elo50 最近、出道年相近的负样本。"""
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    keep = []
    for i in pos:
        d = np.abs(elo50[neg] - elo50[i]) + 5.0 * np.abs(debut_year[neg] - debut_year[i])
        keep.append(i)
        keep.extend(neg[np.argsort(d)[:n_neg_per_pos]])
    return np.array(sorted(set(keep)), dtype=int)


def evaluate_split(y: np.ndarray, feat_sets: dict[str, np.ndarray],
                   is_train: np.ndarray, is_test: np.ndarray,
                   rng: np.random.Generator, n_boot: int) -> tuple[dict, dict]:
    res, probs = {}, {}
    for name, F in feat_sets.items():
        auc, p = probe_auc(F[is_train], y[is_train], F[is_test], y[is_test])
        res[name] = auc
        probs[name] = p
        log.info("split | %-9s AUC=%.4f", name, auc)
    yte = y[is_test]
    res["embed_minus_hand"] = paired_bootstrap_auc_diff(
        yte, probs["embed"], probs["hand"], rng, n_boot)
    res["encompassing"] = encompassing_test(
        yte, probs["elo"], probs["embed"], rng, min(n_boot, 1000))
    return res, probs


def evaluate_cv(y: np.ndarray, feat_sets: dict[str, np.ndarray],
                rng: np.random.Generator, n_boot: int,
                folds: int, repeats: int) -> tuple[dict, dict]:
    """重复分层 K 折 cross-fitting；返回选手级均值 OOF 概率上的指标。"""
    n = len(y)
    pred_sum = {name: np.zeros(n, dtype=float) for name in feat_sets}
    pred_cnt = np.zeros(n, dtype=int)
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=folds, shuffle=True,
                              random_state=int(rng.integers(0, 2**31 - 1)))
        for fold, (tr, te) in enumerate(skf.split(np.zeros(n), y)):
            pred_cnt[te] += 1
            for name, F in feat_sets.items():
                p = fit_predict(F[tr], y[tr], F[te], seed=fold)
                if p is None:
                    continue
                pred_sum[name][te] += p
        log.info("cv repeat %d/%d done", r + 1, repeats)

    res, probs = {}, {}
    for name in feat_sets:
        p_mean = pred_sum[name] / pred_cnt
        probs[name] = p_mean
        res[name] = float(roc_auc_score(y, p_mean))
        log.info("cv | %-9s pooled OOF AUC=%.4f", name, res[name])

    res["embed_minus_hand"] = paired_bootstrap_auc_diff(
        y, probs["embed"], probs["hand"], rng, n_boot)
    res["encompassing"] = encompassing_test(
        y, probs["elo"], probs["embed"], rng, min(n_boot, 1000))
    return res, probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-mode", choices=["split", "cv"], default="cv")
    parser.add_argument("--pool", choices=["mean", "meanstd", "rich"], default="mean")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-repeats", type=int, default=20)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--emb-tag", type=str, default="pretrain_v2_best_2005")
    parser.add_argument("--windows-file", type=str, default="state_windows_2005.parquet")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(42)

    X, meta = load_embedding_frame(tag=args.emb_tag,
                                   windows_file=args.windows_file)
    meta = meta.reset_index(drop=True)
    lab = build_labels()
    emb = build_features(meta, X, pool=args.pool)
    hand = build_handcrafted(args.windows_file)

    # 结局可观测口径：2005–2016 开启生涯（结局已基本定型）且生涯 >=60 场
    first = pd.to_datetime(lab["first_match_date"])
    players = lab[(lab["n_matches"] >= 60) &
                  (first >= "2005-01-01") & (first <= "2016-12-31")].index
    common = emb.index.intersection(players).intersection(hand.index)
    log.info("players with labels+embed+handcrafted: %d", len(common))

    lab = lab.loc[common]
    feat_sets = {
        "elo": lab[[c for c in lab.columns if c.startswith("elo_")]].to_numpy(),
        "rank": lab[[c for c in lab.columns if c.startswith("rank_")]].to_numpy(),
        "hand": hand.loc[common].to_numpy(),
        "embed": emb.loc[common].to_numpy(),
        "embed+elo": np.hstack([
            emb.loc[common].to_numpy(),
            lab[[c for c in lab.columns if c.startswith("elo_")]].to_numpy(),
        ]),
    }

    player_ids = np.array([str(p) for p in common])
    results = {
        "n_players": int(len(common)),
        "eval_mode": args.eval_mode,
        "pool": args.pool,
        "targets": {},
    }
    splits = load_splits()
    is_test = np.isin(player_ids, list(splits["test"]))
    is_train = np.isin(player_ids, list(splits["train"]))
    if args.eval_mode == "split":
        results["n_test"] = int(is_test.sum())
        results["n_train"] = int(is_train.sum())
    else:
        results["cv"] = {"folds": args.cv_folds, "repeats": args.cv_repeats,
                         "type": "repeated stratified player-level cross-fitting"}

    elo50 = lab["elo_at50"].to_numpy()
    debut_year = pd.to_datetime(lab["first_match_date"]).dt.year.to_numpy()
    strata = pd.qcut(elo50, 5, labels=False, duplicates="drop")
    oof_store = {"players": player_ids}
    for target in ("top20", "top10"):
        y = lab[target].to_numpy()
        log.info("=== %s | positives=%d/%d (%.1f%%) ===",
                 target, int(y.sum()), len(y), 100 * y.mean())
        if args.eval_mode == "split":
            res, probs = evaluate_split(y, feat_sets, is_train, is_test, rng, args.n_boot)
        else:
            res, probs = evaluate_cv(y, feat_sets, rng, args.n_boot,
                                     args.cv_folds, args.cv_repeats)
        if args.eval_mode == "cv":
            res["elo_stratified"] = {
                "embed": stratified_auc(y, probs["embed"], strata),
                "hand": stratified_auc(y, probs["hand"], strata),
            }
            res["elo_stratified"]["embed_minus_hand"] = (
                res["elo_stratified"]["embed"]["weighted"] -
                res["elo_stratified"]["hand"]["weighted"])
            midx = matched_indices(y, elo50, debut_year)
            res["elo_matched"] = {
                "n": int(len(midx)),
                "embed": float(roc_auc_score(y[midx], probs["embed"][midx])),
                "hand": float(roc_auc_score(y[midx], probs["hand"][midx])),
            }
            res["elo_matched"]["embed_minus_hand"] = (
                res["elo_matched"]["embed"] - res["elo_matched"]["hand"])
            oof_store[f"y_{target}"] = y
            for name, p in probs.items():
                oof_store[f"p_{target}_{name}"] = p
        results["targets"][target] = res

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_name = args.out or f"fig6_t1_{args.eval_mode}_{args.emb_tag}.json"
    (TABLES_DIR / out_name).write_text(json.dumps(results, indent=1))
    if args.eval_mode == "cv":
        np.savez(TABLES_DIR / "fig6_t1_cv_oof.npz", **oof_store)
    print(json.dumps(results["targets"], indent=1))


if __name__ == "__main__":
    main()
