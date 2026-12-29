"""Build player_matches_v2.parquet: tour-level main draw + qualifying + challenger.

Reconstructs the upstream W1-W2 pipeline (which shipped only parquet artifacts)
from raw Sackmann CSVs, then extends it with qual/challenger matches.

Usage:
    python -m careertraj.data.build_player_matches_v2 --validate-v1   # main-draw only, diff vs v1
    python -m careertraj.data.build_player_matches_v2                  # full build (main + qual/chall)
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from ..paths import RAW_DIR, PROCESSED_DIR

ATP_RAW = str(RAW_DIR / "sackmann" / "atp")
WTA_RAW = str(RAW_DIR / "sackmann" / "wta")
OUT_DIR = str(PROCESSED_DIR)
YEAR_MIN = 1991

ELO_K = 32.0
ELO_INIT = 1500.0

# ---------------------------------------------------------------- tier maps
ATP_TIER = {"G": "G", "M": "M1000", "A": "low", "C": "chall",
            "F": "F", "D": "team", "O": "O"}
WTA_TIER = {"G": "G", "PM": "M1000", "P": "mid", "T1": "mid", "T2": "mid",
            "I": "mid", "T3": "low", "T4": "low", "T5": "low",
            "W": "mid", "50+H": "low", "35+H": "low",
            "F": "F", "D": "team", "O": "O", "CC": "team",
            "C": "chall", "125": "chall"}
# ITF prize-money levels (10/15/25/50/60/75/80/85/100) -> chall
ITF_MONEY = re.compile(r"^\d{2,3}$")

SET_RE = re.compile(r"^(\d+)-(\d+)(?:\((\d+)\))?$")


def map_tier(tour: str, level: str) -> str | None:
    level = str(level)
    if tour == "ATP":
        return ATP_TIER.get(level)
    t = WTA_TIER.get(level)
    if t is not None:
        return t
    if ITF_MONEY.match(level):
        # WTA ITF money levels: keep >=50k (challenger-equivalent);
        # 10/15/25k are futures-level -> excluded (parity with ATP futures)
        return "chall" if int(level) >= 50 else None
    return None


def parse_score(score: str):
    """Parse winner-perspective score string.

    Returns (sets_w, sets_l, games_w, games_l) or None if unparseable
    (walkovers, no score, etc.). Retirements: partial set games counted,
    partial set itself not awarded.
    """
    if not isinstance(score, str):
        return None
    s = score.strip()
    # upstream drops every non-completed match (retirements, walkovers, defaults)
    if re.search(r"RET|W/O|\bWO\b|DEF|ABD|ABN|Walkover|Played", s, flags=re.I):
        return None
    if not s:
        return None
    sw = sl = gw = gl = 0
    for tok in s.split():
        m = SET_RE.match(tok)
        if not m:
            # e.g. "10-8" match tiebreak in old doubles, or junk -> abort token
            continue
        a, b = int(m.group(1)), int(m.group(2))
        gw += a
        gl += b
        if a > b:
            sw += 1
        elif b > a:
            sl += 1
        # equal games (e.g. 4-4 RET) -> not a completed set
    if sw == 0 and sl == 0:
        return None
    return sw, sl, gw, gl


def load_results(tour: str, include_chall: bool) -> pd.DataFrame:
    """Load and concat raw match CSVs for one tour."""
    raw_dir = ATP_RAW if tour == "ATP" else WTA_RAW
    frames = []
    patterns = [f"{tour.lower()}_matches_*.csv"]
    if include_chall:
        patterns.append(f"{tour.lower()}_matches_qual_{'chall' if tour=='ATP' else 'itf'}_*.csv")
    for pat in patterns:
        for f in sorted(glob.glob(os.path.join(raw_dir, pat))):
            base = os.path.basename(f)
            if "doubles" in base or "futures" in base:
                continue
            is_qual = "qual" in base
            if ("qual" in pat) != is_qual:
                continue
            m_yr = re.search(r"_(\d{4})\.csv$", base)
            if not m_yr:
                continue
            year = int(m_yr.group(1))
            if year < YEAR_MIN:
                continue
            d = pd.read_csv(f, low_memory=False)
            d["src_file"] = os.path.basename(f)
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["tour"] = tour
    df["tier"] = [map_tier(tour, lv) for lv in df["tourney_level"]]
    bad = df["tier"].isna()
    if bad.any():
        print(f"  WARN unmapped levels {tour}: "
              f"{df.loc[bad,'tourney_level'].value_counts().to_dict()}")
        df = df[~bad].copy()
    df["is_team"] = df["tier"] == "team"
    return df


def compute_elo(matches: pd.DataFrame) -> pd.DataFrame:
    """Add pre-match elo/elo_surf for winner and loser. Chronological update."""
    elo: dict[int, float] = {}
    elo_s: dict[tuple[int, str], float] = {}
    w_elo = np.empty(len(matches)); l_elo = np.empty(len(matches))
    w_elos = np.empty(len(matches)); l_elos = np.empty(len(matches))
    wids = matches["winner_id"].to_numpy()
    lids = matches["loser_id"].to_numpy()
    surfs = matches["surface"].fillna("Unknown").to_numpy()
    for i in range(len(matches)):
        w, l, s = int(wids[i]), int(lids[i]), surfs[i]
        we = elo.get(w, ELO_INIT); le = elo.get(l, ELO_INIT)
        wes = elo_s.get((w, s), ELO_INIT); les = elo_s.get((l, s), ELO_INIT)
        w_elo[i] = we; l_elo[i] = le; w_elos[i] = wes; l_elos[i] = les
        exp_w = 1.0 / (1.0 + 10.0 ** ((le - we) / 400.0))
        delta = ELO_K * (1.0 - exp_w)
        elo[w] = we + delta; elo[l] = le - delta
        exp_ws = 1.0 / (1.0 + 10.0 ** ((les - wes) / 400.0))
        ds = ELO_K * (1.0 - exp_ws)
        elo_s[(w, s)] = wes + ds; elo_s[(l, s)] = les - ds
    matches = matches.copy()
    matches["winner_elo_pre"] = w_elo; matches["loser_elo_pre"] = l_elo
    matches["winner_elo_surf_pre"] = w_elos; matches["loser_elo_surf_pre"] = l_elos
    return matches


def build_matches(include_chall: bool) -> pd.DataFrame:
    atp = load_results("ATP", include_chall)
    wta = load_results("WTA", include_chall)
    df = pd.concat([atp, wta], ignore_index=True)

    df["surface"] = df["surface"].fillna("Unknown")
    df.loc[df["surface"].str.lower() == "clay", "surface"] = "Clay"
    df["date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d")

    parsed = df["score"].map(parse_score)
    ok = parsed.notna()
    print(f"  score parse: dropped {(~ok).sum()} of {len(df)} "
          f"(walkovers/unparseable)")
    df = df[ok].copy()
    sw = [p[0] for p in parsed[ok]]; sl = [p[1] for p in parsed[ok]]
    gw = [p[2] for p in parsed[ok]]; gl = [p[3] for p in parsed[ok]]
    df["sets_w"], df["sets_l"] = sw, sl
    df["games_w"], df["games_l"] = gw, gl

    df = df.sort_values(["date", "tourney_id", "match_num"],
                        kind="mergesort").reset_index(drop=True)
    df = compute_elo(df)
    return df


def to_player_rows(m: pd.DataFrame) -> pd.DataFrame:
    """Melt match table to one row per player per match."""
    def side(pid, pname, opp_idc, opp_name, won, sw, sl, gw, gl,
             pfx, opfx, elo_c, opp_elo_c, selo_c, opp_selo_c, rank_c, opp_rank_c,
             age_c, ht_c, hand_c):
        return pd.DataFrame({
            "player_id": m[pid].astype("int64"),
            "player_name": m[pname].astype("string"),
            "opp_id": m[opp_idc].astype("int64"),
            "opp_name": m[opp_name].astype("string"),
            "won": won,
            "sets_won": m[sw].astype("int64"), "sets_lost": m[sl].astype("int64"),
            "games_won": m[gw].astype("int64"), "games_lost": m[gl].astype("int64"),
            "svpt": m[f"{pfx}svpt"], "firstIn": m[f"{pfx}1stIn"],
            "firstWon": m[f"{pfx}1stWon"], "secondWon": m[f"{pfx}2ndWon"],
            "ace": m[f"{pfx}ace"], "df": m[f"{pfx}df"],
            "bpSaved": m[f"{pfx}bpSaved"], "bpFaced": m[f"{pfx}bpFaced"],
            "opp_svpt": m[f"{opfx}svpt"], "opp_firstIn": m[f"{opfx}1stIn"],
            "opp_firstWon": m[f"{opfx}1stWon"], "opp_secondWon": m[f"{opfx}2ndWon"],
            "opp_bpSaved": m[f"{opfx}bpSaved"], "opp_bpFaced": m[f"{opfx}bpFaced"],
            "opp_elo": m[opp_elo_c], "opp_elo_surf": m[opp_selo_c],
            "opp_rank": m[opp_rank_c].astype("float64"),
            "elo": m[elo_c], "elo_surf": m[selo_c],
            "rank": m[rank_c].astype("float64"),
            "age": m[age_c], "ht": m[ht_c], "hand": m[hand_c].astype("string"),
        })

    common = ["tour", "date", "tourney_id", "tier", "is_team", "surface",
              "best_of", "round"]
    w = side("winner_id", "winner_name", "loser_id", "loser_name", 1,
             "sets_w", "sets_l", "games_w", "games_l", "w_", "l_",
             "winner_elo_pre", "loser_elo_pre",
             "winner_elo_surf_pre", "loser_elo_surf_pre",
             "winner_rank", "loser_rank", "winner_age", "winner_ht", "winner_hand")
    l = side("loser_id", "loser_name", "winner_id", "winner_name", 0,
             "sets_l", "sets_w", "games_l", "games_w", "l_", "w_",
             "loser_elo_pre", "winner_elo_pre",
             "loser_elo_surf_pre", "winner_elo_surf_pre",
             "loser_rank", "winner_rank", "loser_age", "loser_ht", "loser_hand")
    out = pd.concat([w, l], ignore_index=True)
    out = pd.concat([out, m[common].iloc[list(range(len(m))) * 2]
                     .reset_index(drop=True)], axis=1)
    return out


def add_derived(pm: pd.DataFrame) -> pd.DataFrame:
    def div(a, b):
        return np.where(b > 0, a / b, np.nan)
    pm["firstIn_pct"] = div(pm["firstIn"], pm["svpt"])
    pm["firstWon_pct"] = div(pm["firstWon"], pm["firstIn"])
    pm["secondWon_pct"] = div(pm["secondWon"], pm["svpt"] - pm["firstIn"])
    pm["ace_per_pt"] = div(pm["ace"], pm["svpt"])
    pm["df_per_pt"] = div(pm["df"], pm["svpt"])
    pm["bpSaved_pct"] = div(pm["bpSaved"], pm["bpFaced"])
    # return games: opponent's serve
    pm["ret_firstWon_pct"] = div(pm["opp_firstIn"] - pm["opp_firstWon"],
                                 pm["opp_firstIn"])
    pm["ret_secondWon_pct"] = div(
        (pm["opp_svpt"] - pm["opp_firstIn"]) - pm["opp_secondWon"],
        pm["opp_svpt"] - pm["opp_firstIn"])
    pm["bpConv_pct"] = div(pm["opp_bpFaced"] - pm["opp_bpSaved"],
                           pm["opp_bpFaced"])
    own_won = pm["firstWon"] + pm["secondWon"]
    opp_won = pm["opp_firstWon"] + pm["opp_secondWon"]
    pm["dominance_ratio"] = div(
        (pm["opp_svpt"] - opp_won) / np.maximum(pm["opp_svpt"], 1),
        (pm["svpt"] - own_won) / np.maximum(pm["svpt"], 1))
    pm["elo_diff"] = pm["elo"] - pm["opp_elo"]

    pm = pm.sort_values(["player_id", "date", "tourney_id"],
                        kind="mergesort").reset_index(drop=True)
    pm["career_match_no"] = pm.groupby("player_id").cumcount() + 1
    pm["days_since_prev"] = pm.groupby("player_id")["date"].diff().dt.days
    # restore chronological-global order
    pm = pm.sort_values(["date", "tourney_id"], kind="mergesort").reset_index(drop=True)
    return pm


COLS = ["player_id", "player_name", "tour", "date", "tourney_id", "tier",
        "is_team", "surface", "best_of", "round", "opp_id", "opp_name",
        "opp_elo", "opp_elo_surf", "opp_rank", "won", "sets_won", "sets_lost",
        "games_won", "games_lost", "svpt", "firstIn", "firstWon", "secondWon",
        "ace", "df", "bpSaved", "bpFaced", "opp_svpt", "opp_firstIn",
        "opp_firstWon", "opp_secondWon", "opp_bpSaved", "opp_bpFaced",
        "age", "ht", "hand", "rank", "elo", "elo_surf", "firstIn_pct",
        "firstWon_pct", "secondWon_pct", "ace_per_pt", "df_per_pt",
        "bpSaved_pct", "ret_firstWon_pct", "ret_secondWon_pct", "bpConv_pct",
        "dominance_ratio", "elo_diff", "career_match_no", "days_since_prev"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-v1", action="store_true",
                    help="main-draw only; diff against existing parquet")
    args = ap.parse_args()
    include_chall = not args.validate_v1

    print(f"Building matches (include_chall={include_chall}) ...")
    m = build_matches(include_chall)
    print(f"  matches: {len(m)} rows "
          f"({m['date'].min().date()} .. {m['date'].max().date()})")
    print("  tiers:", m.groupby(["tour", "tier"]).size().to_dict())

    print("Melting to player rows ...")
    pm = to_player_rows(m)
    pm = add_derived(pm)
    pm = pm[COLS]
    pm["is_team"] = pm["is_team"].astype(bool)
    print(f"  player_matches: {len(pm)} rows, {pm['player_id'].nunique()} players")

    if args.validate_v1:
        v1 = pd.read_parquet(os.path.join(OUT_DIR, "player_matches.parquet"))
        print(f"  v1: {len(v1)} rows, {v1['player_id'].nunique()} players")
        print(f"  rows match: {len(v1) == len(pm)}")
        # elo spot-check on shared keys
        a = pm[["player_id", "date", "tourney_id", "opp_id", "elo", "opp_elo"]]
        b = v1[["player_id", "date", "tourney_id", "opp_id", "elo", "opp_elo"]]
        j = a.merge(b, on=["player_id", "date", "tourney_id", "opp_id"],
                    suffixes=("_new", "_v1"))
        d = (j["elo_new"] - j["elo_v1"]).abs()
        print(f"  elo diff: max={d.max():.4f} mean={d.mean():.6f} "
              f"over {len(j)} merged rows")
        return

    out = os.path.join(OUT_DIR, "player_matches_v2.parquet")
    os.makedirs(OUT_DIR, exist_ok=True)
    pm.to_parquet(out, index=False)
    print(f"Saved {out}")
    for c in ("winner_seed", "loser_seed"):
        m[c] = m[c].astype("string")
    mout = os.path.join(OUT_DIR, "matches_v2.parquet")
    m.to_parquet(mout, index=False)
    print(f"Saved {mout}")


if __name__ == "__main__":
    main()
