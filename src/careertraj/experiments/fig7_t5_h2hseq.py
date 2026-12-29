"""T5-H2H-Seq：历史交手的状态序列建模。

对每场 A vs B（时刻 t），找到两人全部历史交手；每次历史交手 j 用
  [d_j = stateA(j-) - stateB(j-)（512 维短回望嵌入差）、A 是否赢、盘分差、
   局分差、是否同场地、log(距今+1)]
表示，按距今指数衰减聚合成 H2H 记忆向量，与当前 d_t 拼接训练 LR。

对照：fig7_t5_shortlook（聚合 H2H 统计量版）。

用法：
  python -m careertraj.experiments.fig7_t5_h2hseq --emb-stem pretrain_v11_best --n 10
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, PLAYER_MATCHES_PARQUET, TABLES_DIR
from .fig7_t5 import H2H_COLS

log = logging.getLogger("fig7_t5_h2hseq")

DECAY = 0.5  # 每往前一次交手权重减半
MAX_H2H = 5  # 最多取最近 5 次交手


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-stem", default="pretrain_v11_best")
    ap.add_argument("--n", type=int, default=10, help="短回望窗口")
    ap.add_argument("--mode", choices=["diff", "concat"], default="diff")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    # ---- 短回望嵌入 (player, end) -> 512d ----
    X = np.load(PROCESSED_DIR / f"fig7_t5_shortlook_{args.emb_stem}_n{args.n}.npy",
                mmap_mode="r")
    meta = pd.read_parquet(
        PROCESSED_DIR / f"fig7_t5_shortlook_{args.emb_stem}_n{args.n}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    key2row = {(p, int(e)): i for i, (p, e) in
               enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
    log.info("shortlook states: %d", len(key2row))

    # ---- 历史交手索引：pair -> [meeting,...]（胜者行去重）----
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=[
        "player_id", "opp_id", "date", "tourney_id", "career_match_no", "won",
        "sets_won", "sets_lost", "games_won", "games_lost", "surface"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm["opp_id"] = pm["opp_id"].astype(str)
    pm["date"] = pd.to_datetime(pm["date"])
    w = pm[pm["won"] == 1].copy()
    mirror = pm[["player_id", "opp_id", "date", "tourney_id", "career_match_no"]]
    mirror = mirror.rename(columns={"player_id": "opp_id", "opp_id": "player_id",
                                    "career_match_no": "opp_career_match_no"})
    w = w.merge(mirror, on=["player_id", "opp_id", "date", "tourney_id"], how="left")
    log.info("unique meetings: %d", len(w))

    h2h_idx: dict[tuple, list] = defaultdict(list)
    for r in w.itertuples(index=False):
        a, b = sorted([r.player_id, r.opp_id])
        h2h_idx[(a, b)].append((
            r.date, r.player_id, int(r.career_match_no),
            int(r.opp_career_match_no),  # 胜方 id / 胜方 k / 负方 k
            int(r.sets_won) - int(r.sets_lost),
            int(r.games_won) - int(r.games_lost), r.surface))
    for v in h2h_idx.values():
        v.sort(key=lambda t: t[0])
    log.info("pairs with h2h: %d", len(h2h_idx))

    # ---- T5 比赛表 ----
    matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches_v2.parquet")
    for c in ("A", "B"):
        matches[c] = matches[c].astype(str)
    matches["date"] = pd.to_datetime(matches["date"])
    ok_v9 = np.load(PROCESSED_DIR / "fig7_t5_states_pretrain_v9_best.npz")["ok"]
    y = matches["A_won"].to_numpy()
    year = matches["date"].dt.year.to_numpy()
    z = np.load(PROCESSED_DIR / "fig7_t5_cache_v2.npz", allow_pickle=True)
    h2h_agg = pd.DataFrame(z["h2h"], columns=H2H_COLS).fillna(0.0).to_numpy(
        dtype="float32")
    ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(float)
    ctx["is_bo5"] = (matches["best_of"] == 5).astype(float)
    ctx = ctx.to_numpy(dtype="float32")

    Xm = np.asarray(X)
    d = Xm.shape[1]
    dim_pair = d if args.mode == "diff" else 2 * d

    def pair_state(pa, ka, pb, kb):
        ra = key2row.get((pa, ka - 1))
        rb = key2row.get((pb, kb - 1))
        if ra is None or rb is None:
            return None
        if args.mode == "diff":
            return Xm[ra] - Xm[rb]
        return np.concatenate([Xm[ra], Xm[rb]])

    nM = len(matches)
    Dcur = np.zeros((nM, dim_pair), dtype="float32")
    Hmem = np.zeros((nM, dim_pair), dtype="float32")
    Hstat = np.zeros((nM, 5), dtype="float32")  # n, decay_wr, 盘分, 局分, 同场地率
    has = np.zeros(nM, dtype=bool)
    n_h2h_found = 0

    for i in range(nM):
        r = matches.iloc[i]
        pa, pb, ka, kb = r["A"], r["B"], int(r["kA"]), int(r["kB"])
        cur = pair_state(pa, ka, pb, kb)
        if cur is None:
            continue
        has[i] = True
        Dcur[i] = cur
        a, b = sorted([pa, pb])
        hist = [m for m in h2h_idx.get((a, b), []) if m[0] < r["date"]]
        if not hist:
            continue
        n_h2h_found += 1
        hist = hist[-MAX_H2H:][::-1]  # 最近优先
        wsum = 0.0
        acc = np.zeros(dim_pair, dtype="float64")
        wr = 0.0; sd = 0.0; gd = 0.0; ss = 0.0
        for j, (dt, wid, kw, kl, sdiff, gdiff, surf) in enumerate(hist):
            wj = DECAY ** j
            if wid == pa:
                sj = pair_state(pa, kw, pb, kl)
                a_won = 1.0
            else:
                sj = pair_state(pb, kw, pa, kl)
                if sj is not None and args.mode == "diff":
                    sj = -sj  # 换回 A 朝向
                a_won = 0.0
            if sj is None:
                continue
            acc += wj * sj
            sgn = 1.0 if a_won else -1.0
            wr += wj * a_won
            sd += wj * sgn * sdiff
            gd += wj * sgn * gdiff
            ss += wj * float(surf == r["surface"])
            wsum += wj
        if wsum > 0:
            Hmem[i] = (acc / wsum).astype("float32")
            Hstat[i] = [len(hist), wr / wsum, sd / wsum, gd / wsum, ss / wsum]
        if i % 100000 == 0:
            log.info("row %d/%d, h2h found %d", i, nM, n_h2h_found)

    log.info("coverage: states %.3f, with-h2h %d", has.mean(), n_h2h_found)
    F = np.hstack([Dcur, Hmem, Hstat, h2h_agg, ctx])
    mask = ok_v9 & has
    tr = mask & (year <= 2021)
    te = mask & (year >= 2023)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(F[tr].astype('float32'), y[tr])
    p = clf.predict_proba(F[te].astype('float32'))[:, 1]
    auc = float(roc_auc_score(y[te], p))
    acc_v = float(accuracy_score(y[te], p > 0.5))
    log.info("== h2hseq %s n=%d %s: AUC %.4f acc %.4f (n_test %d) ==",
             args.emb_stem, args.n, args.mode, auc, acc_v, te.sum())

    # 消融：无 H2H 记忆（仅当前状态+ctx）
    F0 = np.hstack([Dcur, h2h_agg, ctx]).astype('float32')
    clf0 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf0.fit(F0[tr], y[tr])
    p0 = clf0.predict_proba(F0[te])[:, 1]
    auc0 = float(roc_auc_score(y[te], p0))
    log.info("== ablation no-h2hmem: AUC %.4f ==", auc0)

    out = {"emb": args.emb_stem, "n": args.n, "mode": args.mode,
           "n_train": int(tr.sum()), "n_test": int(te.sum()),
           "h2h_coverage": float(n_h2h_found / max(has.sum(), 1)),
           "auc": auc, "acc": acc_v, "auc_no_h2hmem": auc0}
    op = TABLES_DIR / f"fig7_t5_h2hseq_{args.emb_stem}_n{args.n}_{args.mode}.json"
    op.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    log.info("saved %s", op)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
