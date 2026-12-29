"""解析 lichess Elite 月度 PGN zip -> 棋手-对局长表 parquet。

与网球 player_matches 同构：每行 = 某棋手的一盘棋。
字段：player, date, color, opponent, player_elo, opp_elo, score(1/0.5/0),
     tc(时限类型 bullet/blitz/rapid/classical), month
只读 headers（跳过着法），速度快。
用法: python parse_elite.py [--months 01 02 ...]
"""
import argparse
import io
import zipfile
from pathlib import Path

import chess.pgn
import pandas as pd

ROOT = Path(__file__).resolve().parent


def tc_class(tc: str) -> str:
    """TimeControl '300+3' -> 按主时间分类。"""
    try:
        base = int(tc.split("+")[0])
    except Exception:
        return "unknown"
    if base < 180:
        return "bullet"
    if base < 600:
        return "blitz"
    if base < 3600:
        return "rapid"
    return "classical"


SCORE = {"1-0": (1.0, 0.0), "0-1": (0.0, 1.0), "1/2-1/2": (0.5, 0.5)}


def parse_month(month: str) -> pd.DataFrame:
    zpath = ROOT / f"lichess_elite_2021-{month}.zip"
    rows = []
    with zipfile.ZipFile(zpath) as zf:
        for name in zf.namelist():
            if not name.endswith(".pgn"):
                continue
            with zf.open(name) as f:
                text = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
                while True:
                    try:
                        h = chess.pgn.read_headers(text)
                    except Exception:
                        break
                    if h is None:
                        break
                    w, b = h.get("White", "?"), h.get("Black", "?")
                    res = h.get("Result", "*")
                    if res not in SCORE or w == "?" or b == "?":
                        continue
                    try:
                        we, be = int(h.get("WhiteElo", 0)), int(h.get("BlackElo", 0))
                    except ValueError:
                        continue
                    if we < 2000 or be < 2000:
                        continue
                    date = h.get("Date", "").replace(".", "-")
                    tc = tc_class(h.get("TimeControl", ""))
                    sw, sb = SCORE[res]
                    rows.append((w, date, "W", b, we, be, sw, tc))
                    rows.append((b, date, "B", w, be, we, sb, tc))
    df = pd.DataFrame(rows, columns=["player", "date", "color", "opponent",
                                     "player_elo", "opp_elo", "score", "tc"])
    df["month"] = month
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", nargs="*", default=None)
    args = ap.parse_args()
    months = args.months or [f"{m:02d}" for m in range(1, 13)]
    frames = []
    for m in months:
        if not (ROOT / f"lichess_elite_2021-{m}.zip").exists():
            print(f"skip {m} (zip missing)")
            continue
        df = parse_month(m)
        print(f"2021-{m}: {len(df)} player-games, {df['player'].nunique()} players")
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    out = ROOT / "chess_player_games_2021.parquet"
    all_df.to_parquet(out)
    print(f"saved {out} rows={len(all_df)} players={all_df['player'].nunique()}")


if __name__ == "__main__":
    main()
