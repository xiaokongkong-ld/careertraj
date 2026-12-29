"""Fig 7 / T5：比赛级预测（单场胜率）。

建模：t 时刻 A vs B ->
  state_A, state_B = v2 基座编码的、结束点严格早于本场 career_match_no 的最近窗口 state
  特征 = [state_A - state_B] + H2H(5) + 场地/级别 one-hot + elo_diff（仅对照变体）
评估：按时间切分 train(<=2021) / val(2022) / test(2023+)，logloss 主指标 + AUC + Brier。
基线：elo_diff LR、手工近期形态 + ExtraTrees。
lookback 扫描：最近 1/2/3 个窗口（≈20/40/60 场）的 state 均值。

用法：
  python -m careertraj.experiments.fig7_t5 --lookbacks 1 2 3
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, PLAYER_MATCHES_PARQUET, TABLES_DIR

log = logging.getLogger("fig7_t5")
import os as _os
EMB_TAG = _os.environ.get("CAREERTRAJ_EMB_TAG", "pretrain_v2_best_2005")

H2H_COLS = ["h2h_n", "h2h_wr", "h2h_surf_wr", "h2h_recent_wr", "h2h_days"]


def load_embeddings():
    X = np.load(PROCESSED_DIR / f"embeddings_{EMB_TAG}.npy", mmap_mode="r")
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{EMB_TAG}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    # player -> (sorted ends, row indices)
    by_player = {}
    for pid, g in meta.groupby("player_id"):
        g = g.sort_values("end_career_match_no")
        by_player[pid] = (g["end_career_match_no"].to_numpy(),
                          g.index.to_numpy())
    return np.asarray(X), by_player


def states_for(by_player, X, pid: str, k: int, n: int,
               decay: float | None = None) -> np.ndarray | None:
    """player 在第 k 场前的最近 n 个窗口 state 聚合；decay 为窗口级指数衰减
    （最近的窗口权重 1，每往前一个窗口乘 decay），None = 等权。不足则 None。"""
    ent = by_player.get(pid)
    if ent is None:
        return None
    ends, rows = ent
    j = np.searchsorted(ends, k - 1, side="right") - 1
    if j < 0:
        return None
    sel = rows[max(0, j - n + 1): j + 1]
    S = X[sel]
    if decay is None or len(sel) == 1:
        return S.mean(axis=0)
    w = decay ** np.arange(len(sel) - 1, -1, -1, dtype=float)
    return (S * (w / w.sum())[:, None]).sum(axis=0)


def build_matches() -> pd.DataFrame:
    """去重后的单场表：A/B 定向（id 大者为 A），label = A 是否获胜。"""
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=[
        "player_id", "opp_id", "date", "tourney_id", "surface", "tier",
        "best_of", "career_match_no", "won", "elo", "opp_elo", "rank",
        "opp_rank", "age"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm["opp_id"] = pm["opp_id"].astype(str)
    pm["date"] = pd.to_datetime(pm["date"])
    w = pm[pm["won"] == 1].copy()  # 胜方行 = 唯一比赛
    # 找镜像行拿负方 career_match_no
    mirror = pm[["player_id", "opp_id", "date", "tourney_id", "career_match_no"]]
    mirror = mirror.rename(columns={
        "player_id": "opp_id", "opp_id": "player_id",
        "career_match_no": "opp_career_match_no"})
    w = w.merge(mirror, on=["player_id", "opp_id", "date", "tourney_id"],
                how="left")
    w["opp_elo_l"] = w["opp_elo"]  # 负方 elo（胜方行的 opp_elo 即负方）
    a_is_winner = w["player_id"] > w["opp_id"]
    out = pd.DataFrame({
        "date": w["date"], "tourney_id": w["tourney_id"],
        "surface": w["surface"], "tier": w["tier"], "best_of": w["best_of"],
        "A": np.where(a_is_winner, w["player_id"], w["opp_id"]),
        "B": np.where(a_is_winner, w["opp_id"], w["player_id"]),
        "kA": np.where(a_is_winner, w["career_match_no"],
                       w["opp_career_match_no"]),
        "kB": np.where(a_is_winner, w["opp_career_match_no"],
                       w["career_match_no"]),
        "A_won": a_is_winner.astype(int),
        "eloA": np.where(a_is_winner, w["elo"], w["opp_elo_l"]),
        "eloB": np.where(a_is_winner, w["opp_elo_l"], w["elo"]),
        "rankA": np.where(a_is_winner, w["rank"], w["opp_rank"]),
        "rankB": np.where(a_is_winner, w["opp_rank"], w["rank"]),
    })
    out["elo_diff"] = out["eloA"] - out["eloB"]
    return out.reset_index(drop=True)


def build_h2h(matches: pd.DataFrame) -> pd.DataFrame:
    """按 pair 累计，严格取比赛日之前。返回 5 个 H2H 特征。"""
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET,
                         columns=["player_id", "opp_id", "date", "surface", "won"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm["opp_id"] = pm["opp_id"].astype(str)
    pm["date"] = pd.to_datetime(pm["date"])
    pm = pm.sort_values("date")
    # pair key：与 matches 的 A/B 定向一致（id 大者为 A）
    a_is_p = pm["player_id"] > pm["opp_id"]
    pm["A"] = np.where(a_is_p, pm["player_id"], pm["opp_id"])
    pm["B"] = np.where(a_is_p, pm["opp_id"], pm["player_id"])
    pm["A_won"] = np.where(a_is_p, pm["won"], 1 - pm["won"])

    feats = {c: np.full(len(matches), np.nan) for c in H2H_COLS}
    midx = matches[["A", "B", "date", "surface"]].copy()
    midx["mi"] = np.arange(len(midx))
    for (a, b), g in midx.groupby(["A", "B"]):
        hist = pm[(pm["A"] == a) & (pm["B"] == b)]
        if hist.empty:
            feats["h2h_n"][g["mi"]] = 0
            continue
        hd = hist["date"].to_numpy(dtype="datetime64[ns]").astype("int64")
        hw = hist["A_won"].to_numpy(dtype=float)
        hs = hist["surface"].to_numpy()
        two_years = 730 * 86400 * 10**9
        for _, r in g.iterrows():
            d = r["date"].value  # int64 ns
            j = np.searchsorted(hd, d, side="left")
            mi = r["mi"]
            feats["h2h_n"][mi] = j
            if j == 0:
                continue
            feats["h2h_wr"][mi] = hw[:j].mean()
            feats["h2h_days"][mi] = (d - hd[j - 1]) / (86400 * 10**9)
            smask = hs[:j] == r["surface"]
            if smask.sum() > 0:
                feats["h2h_surf_wr"][mi] = hw[:j][smask].mean()
            rmask = hd[:j] >= d - two_years
            if rmask.sum() > 0:
                feats["h2h_recent_wr"][mi] = hw[:j][rmask].mean()
    return pd.DataFrame(feats)


def form_features(matches: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """手工基线：双方最近 n 场胜率/dominance/对手强度 + elo/rank 差（cumsum 向量化）。"""
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=[
        "player_id", "career_match_no", "won", "dominance_ratio", "opp_elo"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm = pm.sort_values(["player_id", "career_match_no"])
    stats = {}
    for p, g in pm.groupby("player_id"):
        ks = g["career_match_no"].to_numpy()
        W = np.cumsum(np.concatenate([[0.0], g["won"].to_numpy(dtype=float)]))
        Dm = np.cumsum(np.concatenate([[0.0], g["dominance_ratio"]
                                       .fillna(0).to_numpy(dtype=float)]))
        O = np.cumsum(np.concatenate([[0.0], g["opp_elo"]
                                      .fillna(1500).to_numpy(dtype=float)]))
        stats[p] = (ks, W, Dm, O)
    out = {f"{s}_{c}{n}": np.full(len(matches), np.nan)
           for s in ("A", "B") for c in ("wr", "dom", "oppo")}
    for i, (a, b, ka, kb) in enumerate(zip(
            matches["A"], matches["B"], matches["kA"], matches["kB"])):
        for side, pid, k in (("A", a, ka), ("B", b, kb)):
            ent = stats.get(pid)
            if ent is None or np.isnan(k):
                continue
            ks, W, Dm, O = ent
            j = int(np.searchsorted(ks, k - 1, side="right"))  # 前 j 场（不含本场）
            s = max(0, j - n)
            cnt = j - s
            if cnt < 5:
                continue
            out[f"{side}_wr{n}"][i] = (W[j] - W[s]) / cnt
            out[f"{side}_dom{n}"][i] = (Dm[j] - Dm[s]) / cnt
            out[f"{side}_oppo{n}"][i] = (O[j] - O[s]) / cnt
    F = pd.DataFrame(out)
    F["elo_diff"] = matches["elo_diff"]
    F["rank_diff"] = np.log1p(matches["rankB"]) - np.log1p(matches["rankA"])
    return F


def evaluate(y, p, tag):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {f"{tag}_logloss": float(log_loss(y, p)),
            f"{tag}_auc": float(roc_auc_score(y, p)),
            f"{tag}_brier": float(brier_score_loss(y, p)),
            f"{tag}_acc": float(((p > 0.5).astype(int) == y).mean())}


def main() -> None:
    global EMB_TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookbacks", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--decays", nargs="+", type=float, default=[None],
                    help="窗口级指数衰减，None=等权；如 0.7 0.4")
    ap.add_argument("--emb-tag", default=EMB_TAG,
                    help="嵌入文件标签 embeddings_<tag>.npy（默认 v2）")
    args = ap.parse_args()
    EMB_TAG = args.emb_tag
    tag_suffix = "" if EMB_TAG == "pretrain_v2_best_2005" else f"_{EMB_TAG}"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import os
    data_tag = os.environ.get("CAREERTRAJ_FIG7_TAG", "")
    cache = PROCESSED_DIR / f"fig7_t5_cache{data_tag}.npz"
    if cache.exists():
        log.info("load cache %s", cache)
        z = np.load(cache, allow_pickle=True)
        matches = pd.read_parquet(PROCESSED_DIR / f"fig7_t5_matches{data_tag}.parquet")
        h2h = pd.DataFrame(z["h2h"], columns=H2H_COLS)
        form = pd.DataFrame(z["form"], columns=z["form_cols"].tolist())
    else:
        log.info("build matches ...")
        matches = build_matches()
        log.info("unique matches: %d", len(matches))
        log.info("build h2h ...")
        h2h = build_h2h(matches)
        log.info("build form features ...")
        form = form_features(matches)
        matches.to_parquet(PROCESSED_DIR / f"fig7_t5_matches{data_tag}.parquet")
        np.savez_compressed(cache, h2h=h2h.to_numpy(),
                            form=form.to_numpy(),
                            form_cols=np.array(form.columns.tolist()))

    # 时间切分
    y = matches["A_won"].to_numpy()
    year = matches["date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_va = (year == 2022).to_numpy()
    is_te = (year >= 2023).to_numpy()
    log.info("split sizes: train=%d val=%d test=%d",
             is_tr.sum(), is_va.sum(), is_te.sum())

    ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(float)
    ctx["is_bo5"] = (matches["best_of"] == 5).astype(float)
    h2h_f = h2h.fillna(0.0).to_numpy()
    ctx_f = ctx.to_numpy()
    results = {"n_matches": len(matches),
               "split": {"train": int(is_tr.sum()), "val": int(is_va.sum()),
                         "test": int(is_te.sum())},
               "targets": {}}

    # ---- ours 的状态与覆盖率掩码（先算 n=1 得到 ok，供统一口径评估） ----
    log.info("load embeddings ...")
    X, by_player = load_embeddings()
    state_cache = PROCESSED_DIR / f"fig7_t5_states{tag_suffix}.npz"
    if state_cache.exists():
        z = np.load(state_cache)
        ok = z["ok"]
    else:
        SA0 = np.zeros((len(matches), X.shape[1]), dtype=np.float32)
        SB0 = np.zeros_like(SA0)
        ok = np.zeros(len(matches), dtype=bool)
        for i, r in enumerate(matches.itertuples()):
            if np.isnan(r.kA) or np.isnan(r.kB):
                continue
            sa = states_for(by_player, X, r.A, int(r.kA), 1)
            sb = states_for(by_player, X, r.B, int(r.kB), 1)
            if sa is not None and sb is not None:
                SA0[i], SB0[i], ok[i] = sa, sb, True
        np.savez_compressed(state_cache, SA=SA0, SB=SB0, ok=ok)
    log.info("coverage %.3f (ok=%d)", ok.mean(), ok.sum())

    def eval_row(clf_pred, tag):
        """同时在全集与覆盖率子集上评估，统一口径看 ok 子集。"""
        p = clf_pred
        return {"test": evaluate(y[is_te], p[is_te], "p"),
                "test_ok": evaluate(y[ok & is_te], p[ok & is_te], "p"),
                "val_ok": evaluate(y[ok & is_va], p[ok & is_va], "p")}

    elo_f = matches[["elo_diff"]].to_numpy()
    # ---- 基线 1：Elo ----
    for tag, F in [("elo", elo_f), ("elo+h2h", np.hstack([elo_f, h2h_f]))]:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(F[is_tr], y[is_tr])
        results["targets"][tag] = eval_row(clf.predict_proba(F)[:, 1], tag)
        log.info("%s: %s", tag, results["targets"][tag])

    # ---- 基线 2：手工近期形态 + ExtraTrees ----
    F_form = np.hstack([form.fillna(form.median(numeric_only=True)).fillna(0).to_numpy(),
                        h2h_f, ctx_f])
    et = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=20, n_jobs=-1,
                              random_state=42)
    et.fit(F_form[is_tr], y[is_tr])
    results["targets"]["form_extratrees"] = eval_row(et.predict_proba(F_form)[:, 1],
                                                     "form_extratrees")
    log.info("form_extratrees: %s", results["targets"]["form_extratrees"])

    # ---- ours：基座 state diff（+elo）+ H2H + 上下文，lookback 扫描 ----
    for n in args.lookbacks:
        for decay in args.decays:
            SA = np.zeros((len(matches), X.shape[1]), dtype=np.float32)
            SB = np.zeros_like(SA)
            for i, r in enumerate(matches.itertuples()):
                if not ok[i]:
                    continue
                sa = states_for(by_player, X, r.A, int(r.kA), n, decay)
                sb = states_for(by_player, X, r.B, int(r.kB), n, decay)
                SA[i], SB[i] = sa, sb
            D = SA - SB
            dtag = "" if decay is None else f"_d{decay}"
            for tag, F in [(f"embed_diff_L{n}{dtag}", np.hstack([D, h2h_f, ctx_f])),
                           (f"embed_diff+elo_L{n}{dtag}",
                            np.hstack([D, elo_f, h2h_f, ctx_f]))]:
                tr = ok & is_tr
                clf = make_pipeline(StandardScaler(),
                                    LogisticRegression(max_iter=2000, C=0.1))
                clf.fit(F[tr], y[tr])
                results["targets"][tag] = {"coverage": float(ok.mean()),
                                           **eval_row(clf.predict_proba(F)[:, 1], tag)}
                log.info("%s: %s", tag, results["targets"][tag]["test_ok"])

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / f"fig7_t5{tag_suffix}.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results["targets"], indent=1))


if __name__ == "__main__":
    main()
