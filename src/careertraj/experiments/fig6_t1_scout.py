"""Scouting backtest (paper Table 2): decision-time candidate pools and
fixed-horizon endpoints, evaluated for the learned state, the handcrafted
pipeline, and the Elo trajectory baseline.

Protocol
--------
Each player enters the candidate pool on the day of their 50th professional
match (>=50 career matches, not yet having reached the milestone at entry).
The primary endpoint is first Top-20 within three years of that day; players
with under three years of follow-up are censored (excluded, not negatives).
Two panels:

* Panel A (historical): debuts 2005-2016. Readout = 3x5 stratified
  player-level CV with pooled out-of-fold predictions; the learned state is
  the mean of per-seed OOF predictions (three pre-training seeds).
* Panel B (prospective): players whose 50th match falls after the
  pre-training cutoff (2021-12-31), i.e. strictly unseen by the encoder.
  Readouts are trained on the full historical evaluable cohort and scored
  once on the prospective cohort; evaluation uses only players with full
  three-year follow-up.

Sensitivity variants on Panel A: 2-year and 5-year horizons, early
departures counted as non-attainment, and a Top-10 endpoint.

Inputs (built by scripts/build_v7_data.py and the embed step of
scripts/reproduce/tennis_scout.sh):
  player_matches_v2.parquet, state_windows_2005_v2.parquet, and
  embeddings_pretrain_v18_dual_hoxp_{s42,s123,s2024}_best_2005_v2.npy

Output: results/tables/fig6_t1_scout.json
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, RESULTS_DIR, PLAYER_MATCHES_PARQUET, \
    STATE_WINDOWS_PARQUET
from ..split import load_splits
from .fig6_t1 import build_features, build_handcrafted, build_labels

log = logging.getLogger("fig6_t1_scout")
TABLES = RESULTS_DIR / "tables"

DATA_END = pd.Timestamp("2026-06-02")          # corpus coverage end
PRETRAIN_CUTOFF = pd.Timestamp("2021-12-31")   # pre-training corpus cutoff
HORIZON_YEARS = 3
HORIZON = pd.DateOffset(years=HORIZON_YEARS)

WINDOWS_2005 = "state_windows_2005_v2.parquet"
WINDOW_END = 50   # strict career-early cutoff: only windows ending at or
                  # before the 50th professional match enter any feature
SEEDS = ("s42", "s123", "s2024")
EMB_TAGS = {s: f"pretrain_v18_dual_hoxp_{s}_best_2005_v2" for s in SEEDS}


def read_embed_meta(tag: str) -> pd.DataFrame:
    """Embedding metadata for a tag (same loader as fig6_t1_topn.pd_read,
    duplicated here so this module stays importable without torch)."""
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    return meta.reset_index(drop=True)


def players_with_windows(max_windows: int = 7, min_windows: int = 3,
                         window_end: int = WINDOW_END) -> set[str]:
    """Players with at least `min_windows` state windows ending at or before
    `window_end`. Torch-free replica of the cohort rule in
    PlayerWindowDataset(window_end=50): windows are restricted to players in
    the hashed split union and filtered by the strict cutoff."""
    keep_players = set().union(*load_splits().values())
    win = pd.read_parquet(
        STATE_WINDOWS_PARQUET.with_name(WINDOWS_2005),
        columns=["window_id", "player_id", "end_career_match_no"])
    win = win[win["player_id"].astype(str).isin(keep_players)]
    win = win[win["end_career_match_no"] <= window_end]
    win = win.sort_values(["player_id", "end_career_match_no"])
    out = set()
    for pid, g in win.groupby("player_id"):
        if len(g.index.to_numpy()[:max_windows]) >= min_windows:
            out.add(str(pid))
    return out


# ---------------------------------------------------------------- cohort ---
def build_player_panel() -> pd.DataFrame:
    """One row per player: entry (50th match) date and first-attainment
    dates/match numbers for the ranking milestones and Slam titles."""
    pm = pd.read_parquet(
        PLAYER_MATCHES_PARQUET,
        columns=["player_id", "tour", "date", "tier", "round", "won",
                 "rank", "career_match_no"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm = pm.sort_values(["player_id", "career_match_no"])

    g = pm.groupby("player_id")
    out = pd.DataFrame({
        "tour": g["tour"].first(),
        "first_match_date": g["date"].min(),
        "last_match_date": g["date"].max(),
        "n_matches": g.size(),
        "best_rank": g["rank"].min(),
    })
    m50 = pm[pm["career_match_no"] == 50].set_index("player_id")["date"]
    out["match50_date"] = m50
    for name, thr in [("top20", 20), ("top10", 10), ("top5", 5)]:
        hit = pm[pm["rank"] <= thr].groupby("player_id").agg(
            date=("date", "min"), at_match=("career_match_no", "min"))
        out[f"first_{name}_date"] = hit["date"]
        out[f"first_{name}_match"] = hit["at_match"]
    slam = pm[(pm["tier"] == "G") & (pm["round"] == "F") & (pm["won"] == 1)]
    sg = slam.groupby("player_id")["date"]
    out["first_slam_date"] = sg.min()
    out["n_slams"] = sg.size().reindex(out.index).fillna(0).astype(int)
    return out


def horizon_labels(pan: pd.DataFrame, milestone: str, years: float,
                   retire_negative: bool = False) -> pd.Series:
    """Fixed-horizon endpoint: 1 = attained within `years` of the 50th match,
    0 = full follow-up without attainment, NaN = censored or already
    attained at entry (excluded)."""
    m50 = pan["match50_date"]
    first = pan[f"first_{milestone}_date"]
    at = pan[f"first_{milestone}_match"]
    H = (pd.DateOffset(years=years) if float(years).is_integer()
         else pd.DateOffset(months=int(years * 12)))
    within = first.notna() & (first <= m50 + H)
    full_fu = pan["last_match_date"] >= m50 + H
    lab = pd.Series(
        np.where(within, 1.0, np.where(full_fu | retire_negative, 0.0, np.nan)),
        index=pan.index)
    lab[at < 50] = np.nan
    return lab


# ---------------------------------------------------------------- models ---
def oof_predict(X: np.ndarray, y: np.ndarray, kind: str,
                repeats: int = 3) -> np.ndarray:
    """3x5 stratified CV with pooled out-of-fold predictions."""
    oof = np.zeros(len(y))
    cnt = np.zeros(len(y), dtype=int)
    rng = np.random.default_rng(42)
    for _ in range(repeats):
        skf = StratifiedKFold(5, shuffle=True,
                              random_state=int(rng.integers(0, 2**31 - 1)))
        for tr, te in skf.split(X, y):
            if kind == "lr":
                m = make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=3000, C=1.0))
            else:
                m = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=5,
                                         n_jobs=-1, random_state=0)
            m.fit(X[tr], y[tr])
            oof[te] += m.predict_proba(X[te])[:, 1]
            cnt[te] += 1
    return oof / cnt


def shortlist_hits(y: np.ndarray, score: np.ndarray, years: np.ndarray,
                   frac: float = 0.10) -> dict:
    """Per-year top-`frac` shortlists pooled across years."""
    sel = np.zeros(len(y), dtype=bool)
    for yr in np.unique(years):
        idx = np.where(years == yr)[0]
        k = max(1, int(np.ceil(len(idx) * frac)))
        top = idx[np.argsort(-score[idx])[:k]]
        sel[top] = True
    return {"selected": int(sel.sum()), "hits": int(y[sel].sum()),
            "precision": round(float(y[sel].mean()), 4)}


def shortlist(y: np.ndarray, score: np.ndarray, frac: float = 0.10):
    k = max(1, int(np.ceil(len(y) * frac)))
    sel = np.argsort(-score)[:k]
    return k, int(y[sel].sum()), round(float(y[sel].mean()), 3)


def paired_boot(y, s1, s2, n_boot=2000, seed=0, metric="auc"):
    rng = np.random.default_rng(seed)
    fn = roc_auc_score if metric == "auc" else average_precision_score
    n = len(y)
    d = []
    for _ in range(n_boot):
        b = rng.integers(0, n, n)
        if len(np.unique(y[b])) < 2:
            continue
        d.append(fn(y[b], s1[b]) - fn(y[b], s2[b]))
    d = np.array(d)
    return {"d": round(float(d.mean()), 4),
            "ci": [round(float(np.percentile(d, 2.5)), 4),
                   round(float(np.percentile(d, 97.5)), 4)],
            "P(>0)": round(float((d > 0).mean()), 3)}


# ------------------------------------------------------------------ main ---
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    pan = build_player_panel()
    pan = pan[pan["n_matches"] >= 50]
    y_all = horizon_labels(pan, "top20", HORIZON_YEARS)
    # M3 variant labels: early departures (<3y follow-up because the player
    # stopped competing) count as non-attainment instead of being censored.
    y_all_retire = horizon_labels(pan, "top20", HORIZON_YEARS,
                                  retire_negative=True)

    # Features: everything uses only the first 50 matches (causal).
    win_players = players_with_windows()
    lab = build_labels()
    lab.index = lab.index.astype(str)
    elo_cols = [c for c in lab.columns if c.startswith("elo_")]
    hand_full = build_handcrafted(WINDOWS_2005, window_end=WINDOW_END)
    hand_full.index = hand_full.index.astype(str)

    emb_by_seed = {}
    for s in SEEDS:
        meta = read_embed_meta(EMB_TAGS[s])
        X = np.load(PROCESSED_DIR / f"embeddings_{EMB_TAGS[s]}.npy",
                    mmap_mode="r")
        e = build_features(meta, np.asarray(X), pool="mean",
                           window_end=WINDOW_END)
        e.index = e.index.astype(str)
        emb_by_seed[s] = e
    emb_common = set.intersection(*[set(e.index) for e in emb_by_seed.values()])

    results: dict = {"protocol": {
        "entry": "50th professional match",
        "endpoint": "first Top-20 within 3 years",
        "censoring": "players with <3y follow-up excluded",
        "data_end": str(DATA_END.date()),
        "pretrain_cutoff": str(PRETRAIN_CUTOFF.date())}}

    # ---------------------------------------------------------- Panel A ---
    a = pan[(pan["first_match_date"] >= "2005-01-01") &
            (pan["first_match_date"] <= "2016-12-31")].copy()
    cand = [p for p in a.index if p in emb_common and p in hand_full.index
            and p in lab.index and p in win_players]
    log.info("Panel A candidate pool %d, fully featured %d", len(a), len(cand))

    years = a.loc[cand, "match50_date"].dt.year.to_numpy()
    X_hand = hand_full.loc[cand].to_numpy()
    X_elo = lab.loc[cand, elo_cols].to_numpy()
    X_elo = np.where(np.isnan(X_elo), np.nanmedian(X_elo, axis=0), X_elo)

    panel_a: dict = {}
    for tag, milestone, yrs, rn in [
            ("top20_3y", "top20", 3, False),
            ("top20_3y_retire_neg", "top20", 3, True),
            ("top20_2y", "top20", 2, False),
            ("top20_5y", "top20", 5, False),
            ("top10_3y", "top10", 3, False)]:
        yv = horizon_labels(a, milestone, yrs, retire_negative=rn).loc[cand]
        keep = yv.notna().to_numpy()
        y = yv[keep].to_numpy().astype(int)
        idx = np.where(keep)[0]
        log.info("=== A/%s: n=%d pos=%d (%.1f%%) ===",
                 tag, len(y), y.sum(), 100 * y.mean())

        scores: dict[str, np.ndarray] = {}
        per_seed = []
        for s, e in emb_by_seed.items():
            Xe = e.loc[[cand[i] for i in idx]].to_numpy()
            per_seed.append(oof_predict(Xe, y, "et"))
        scores["embed"] = np.mean(per_seed, axis=0)
        log.info("A/%s per-seed AUC: %s", tag,
                 [round(roc_auc_score(y, s_), 4) for s_ in per_seed])
        scores["hand"] = oof_predict(X_hand[idx], y, "et")
        scores["elo"] = oof_predict(X_elo[idx], y, "lr")

        entry = {"n": len(y), "pos": int(y.sum()), "models": {}}
        for name, sc in scores.items():
            sl = shortlist_hits(y, sc, years[idx])
            entry["models"][name] = {
                "auc": round(roc_auc_score(y, sc), 4),
                "pr_auc": round(average_precision_score(y, sc), 4),
                "shortlist_top10pct": sl}
            log.info("A/%-8s %-5s AUC %.4f | PR %.4f | shortlist %d/%d hits",
                     tag, name, entry["models"][name]["auc"],
                     entry["models"][name]["pr_auc"], sl["hits"], sl["selected"])
        for metric in ("auc", "pr_auc"):
            entry[f"boot_embed_vs_hand_{metric}"] = paired_boot(
                y, scores["embed"], scores["hand"], metric=metric)
        panel_a[tag] = entry
    results["panel_A_historical"] = panel_a

    # ---------------------------------------------------------- Panel B ---
    first = lab["first_match_date"].astype(str)
    m50 = pd.to_datetime(pan["match50_date"])
    hist = [p for p in lab[(lab["n_matches"] >= 60) &
            (first >= "2005-01-01") & (first <= "2016-12-31")].index
            if p in emb_common and p in hand_full.index
            and p in win_players and pd.notna(y_all.get(p))]
    hist_career = [p for p in lab[(lab["n_matches"] >= 60) &
                   (first >= "2005-01-01") & (first <= "2016-12-31")].index
                   if p in emb_common and p in hand_full.index
                   and p in win_players]
    late = [p for p in lab[(lab["n_matches"] >= 60) &
            (first >= "2017-01-01")].index
            if p in emb_common and p in hand_full.index
            and p in win_players
            and m50.get(p, pd.NaT) > PRETRAIN_CUTOFF]
    # M3 sensitivity variant: decision-time pool additionally includes players
    # whose careers stopped at 50--59 matches (at the 50th-match decision point
    # it is unknowable whether a player will reach 60; they are scored from the
    # same first-50 window and count as non-attainment if they retired early).
    late50 = [p for p in lab[(lab["n_matches"] >= 50) &
              (first >= "2017-01-01")].index
              if p in emb_common and p in hand_full.index
              and p in win_players
              and m50.get(p, pd.NaT) > PRETRAIN_CUTOFF]

    # Maj2 clean variant: drop the 60-match requirement AND require a full
    # potential three-year follow-up at the data end (m50 <= DATA_END - 3y),
    # so standard censoring excludes only genuine early departures.
    m50max = DATA_END - HORIZON
    late3y = [p for p in lab[(lab["n_matches"] >= 50) &
              (first >= "2017-01-01")].index
              if p in emb_common and p in hand_full.index
              and p in win_players
              and m50.get(p, pd.NaT) > PRETRAIN_CUTOFF
              and m50.get(p, pd.NaT) <= m50max]

    ytr_h = y_all.loc[hist].to_numpy().astype(int)
    ytr_c = (lab.loc[hist_career, "best_rank"].to_numpy() <= 20).astype(int)
    log.info("Panel B train pools 3y %d (pos %d) / career %d (pos %d) | "
             "prospective pool %d (w50-incl variant %d)", len(hist),
             ytr_h.sum(), len(hist_career), ytr_c.sum(), len(late), len(late50))

    def et_fit(Xtr_, ytr_):
        m = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=5,
                                 n_jobs=-1, random_state=42)
        m.fit(Xtr_, ytr_)
        return m

    scores_b: dict[str, np.ndarray] = {}
    scores_b50: dict[str, np.ndarray] = {}
    scores_b3y: dict[str, np.ndarray] = {}
    for tag, tr_idx, ytr_ in [("3y", hist, ytr_h),
                              ("career", hist_career, ytr_c)]:
        preds = [et_fit(e.loc[tr_idx].to_numpy(), ytr_)
                 .predict_proba(e.loc[late].to_numpy())[:, 1]
                 for e in emb_by_seed.values()]
        scores_b[f"embed_{tag}"] = np.mean(preds, axis=0)
        preds50 = [et_fit(e.loc[tr_idx].to_numpy(), ytr_)
                   .predict_proba(e.loc[late50].to_numpy())[:, 1]
                   for e in emb_by_seed.values()]
        scores_b50[f"embed_{tag}"] = np.mean(preds50, axis=0)
        preds3y = [et_fit(e.loc[tr_idx].to_numpy(), ytr_)
                   .predict_proba(e.loc[late3y].to_numpy())[:, 1]
                   for e in emb_by_seed.values()]
        scores_b3y[f"embed_{tag}"] = np.mean(preds3y, axis=0)
        med = np.nanmedian(hand_full.loc[tr_idx].to_numpy(), axis=0)
        Xh_tr = np.where(np.isnan(hand_full.loc[tr_idx].to_numpy()), med,
                         hand_full.loc[tr_idx].to_numpy())
        Xh_te = np.where(np.isnan(hand_full.loc[late].to_numpy()), med,
                         hand_full.loc[late].to_numpy())
        scores_b[f"hand_{tag}"] = et_fit(Xh_tr, ytr_).predict_proba(Xh_te)[:, 1]
        Xh_te50 = np.where(np.isnan(hand_full.loc[late50].to_numpy()), med,
                           hand_full.loc[late50].to_numpy())
        scores_b50[f"hand_{tag}"] = et_fit(Xh_tr, ytr_).predict_proba(Xh_te50)[:, 1]
        Xh_te3y = np.where(np.isnan(hand_full.loc[late3y].to_numpy()), med,
                           hand_full.loc[late3y].to_numpy())
        scores_b3y[f"hand_{tag}"] = et_fit(Xh_tr, ytr_).predict_proba(Xh_te3y)[:, 1]
        Xe_tr = lab.loc[tr_idx, elo_cols].to_numpy()
        Xe_te = lab.loc[late, elo_cols].to_numpy()
        Xe_te50 = lab.loc[late50, elo_cols].to_numpy()
        Xe_te3y = lab.loc[late3y, elo_cols].to_numpy()
        mede = np.nanmedian(Xe_tr, axis=0)
        Xe_tr = np.where(np.isnan(Xe_tr), mede, Xe_tr)
        Xe_te = np.where(np.isnan(Xe_te), mede, Xe_te)
        Xe_te50 = np.where(np.isnan(Xe_te50), mede, Xe_te50)
        Xe_te3y = np.where(np.isnan(Xe_te3y), mede, Xe_te3y)
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=3000, C=1.0))
        m.fit(Xe_tr, ytr_)
        scores_b[f"elo_{tag}"] = m.predict_proba(Xe_te)[:, 1]
        m50_ = make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, C=1.0))
        m50_.fit(Xe_tr, ytr_)
        scores_b50[f"elo_{tag}"] = m50_.predict_proba(Xe_te50)[:, 1]
        scores_b3y[f"elo_{tag}"] = m50_.predict_proba(Xe_te3y)[:, 1]

    def eval_panel(scores, pool, tag, labels):
        yl = labels.loc[pool]
        ev = yl.notna().to_numpy()
        y = yl[ev].to_numpy().astype(int)
        log.info("Panel B[%s] evaluable %d, positives %d (%.1f%%)",
                 tag, len(y), y.sum(), 100 * y.mean())
        panel: dict = {"n_late": len(pool), "n_eval": int(ev.sum()),
                       "n_pos": int(y.sum()), "models": {}}
        for name, sc in scores.items():
            se = sc[ev]
            k, hits, prec = shortlist(y, se)
            panel["models"][name] = {
                "auc": round(roc_auc_score(y, se), 4) if len(np.unique(y)) > 1
                else float("nan"),
                "pr_auc": round(average_precision_score(y, se), 4),
                "shortlist": {"k": k, "hits": hits, "precision": prec}}
            log.info("B[%s]/%-6s AUC %.4f | PR %.4f | shortlist %d/%d hits",
                     tag, name, panel["models"][name]["auc"],
                     panel["models"][name]["pr_auc"], hits, k)
        return panel

    panel_b = eval_panel(scores_b, late, "n60", y_all)
    results["panel_B_prospective"] = panel_b
    results["panel_B_prospective_w50incl"] = eval_panel(
        scores_b50, late50, "w50incl", y_all_retire)
    results["panel_B_prospective_w50_3yfu"] = eval_panel(
        scores_b3y, late3y, "w50_3yfu", y_all)

    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / "fig6_t1_scout.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
