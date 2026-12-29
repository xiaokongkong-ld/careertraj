"""围棋跨域验证 - 步骤1：解析 CWI SGF 库，构建 player 视角比赛表。

输入：games/<TOUR>/.../*.sgf（约 10 万局，含重复：赛事目录 + 名手专集）
输出：go_matches.parquet
  player, opp, date, won(1/0.5), game_no, days_gap,
  player_elo, opp_elo, elo_diff, color_idx, tour_idx, player_rank, opp_rank
处理：
- 只读 SGF 头部（PB/PW/BR/WR/RE/DT/EV），不解析棋谱内容；
- 去重键 (PB, PW, DT, RE)；
- RE: B+/W+ 记胜负，和棋(jigo/draw)记 0.5，无结果跳过；
- DT 可能是 YYYY / YYYY-MM / YYYY-MM-DD，缺省补中年/月中；
- 段位映射：p -> 20+n，d -> n，k -> -n，未知 NaN；
- Elo 自算（初值 1500，K=32，按日期顺序）。
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
GAMES = ROOT / "games"

HDR_RE = re.compile(r"(PB|PW|BR|WR|RE|DT)\[([^\]]*)\]")


def parse_date(s: str) -> pd.Timestamp | None:
    s = s.strip()
    m = re.match(r"^(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?", s)
    if not m:
        return None
    y = int(m.group(1))
    mo = int(m.group(2) or 6)
    d = int(m.group(3) or 15)
    try:
        return pd.Timestamp(y, min(mo, 12), min(d, 28))
    except ValueError:
        return None


def rank_val(s: str) -> float:
    s = s.strip().lower()
    m = re.match(r"^(\d+)\s*(p|d|k)", s)
    if not m:
        return np.nan
    n = int(m.group(1))
    kind = m.group(2)
    if kind == "p":
        return 20.0 + n
    if kind == "d":
        return float(n)
    return float(-n)


def parse_result(re_str: str):
    """返回 (black_score) 或 None（无结果）。"""
    s = re_str.strip().upper()
    if not s:
        return None
    if s.startswith("B+"):
        return 1.0
    if s.startswith("W+"):
        return 0.0
    if "JIGO" in s or "DRAW" in s or s == "0":
        return 0.5
    return None


def main():
    rows = []
    seen = set()
    files = list(GAMES.rglob("*.sgf"))
    for f in files:
        try:
            head = f.read_text(encoding="utf-8", errors="ignore")[:800]
        except OSError:
            continue
        props = dict(HDR_RE.findall(head))
        pb, pw = props.get("PB", "").strip(), props.get("PW", "").strip()
        if not pb or not pw:
            continue
        date = parse_date(props.get("DT", ""))
        if date is None or date.year < 1900:
            continue
        score_b = parse_result(props.get("RE", ""))
        if score_b is None:
            continue
        key = (pb, pw, str(date.date()), props.get("RE", "").strip())
        if key in seen:
            continue
        seen.add(key)
        tour = f.relative_to(GAMES).parts[0]
        rows.append((pb, pw, date, score_b,
                     rank_val(props.get("BR", "")),
                     rank_val(props.get("WR", "")), tour))

    df = pd.DataFrame(rows, columns=["black", "white", "date", "score_b",
                                     "brank", "wrank", "tour"])
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)
    print("games:", len(df), "| unique players:",
          len(set(df["black"]) | set(df["white"])))

    # Elo
    elo: dict[str, float] = {}
    eb_list, ew_list = [], []
    K = 32.0
    for r in df.itertuples(index=False):
        b, w = r.black, r.white
        eb, ew = elo.get(b, 1500.0), elo.get(w, 1500.0)
        eb_list.append(eb); ew_list.append(ew)
        pb = 1.0 / (1.0 + 10 ** ((ew - eb) / 400.0))
        elo[b] = eb + K * (r.score_b - pb)
        elo[w] = ew + K * ((1 - r.score_b) - (1 - pb))
    df["belo"], df["welo"] = eb_list, ew_list

    # player 视角双行
    b_rows = pd.DataFrame({
        "player": df["black"], "opp": df["white"], "date": df["date"],
        "won": df["score_b"], "player_elo": df["belo"],
        "opp_elo": df["welo"], "color_idx": 1,
        "player_rank": df["brank"], "opp_rank": df["wrank"],
        "tour": df["tour"]})
    w_rows = pd.DataFrame({
        "player": df["white"], "opp": df["black"], "date": df["date"],
        "won": 1 - df["score_b"], "player_elo": df["welo"],
        "opp_elo": df["belo"], "color_idx": 0,
        "player_rank": df["wrank"], "opp_rank": df["brank"],
        "tour": df["tour"]})
    out_df = pd.concat([b_rows, w_rows], ignore_index=True)
    out_df = out_df.sort_values(["player", "date"], kind="mergesort")
    out_df["game_no"] = out_df.groupby("player").cumcount() + 1
    out_df["days_gap"] = out_df.groupby("player")["date"].diff().dt.days \
        .fillna(0).clip(0, 365)
    out_df["elo_diff"] = out_df["player_elo"] - out_df["opp_elo"]
    out_df["player"] = out_df["player"].astype(str)
    out_df["opp"] = out_df["opp"].astype(str)

    out = ROOT / "go_matches.parquet"
    out_df.to_parquet(out, index=False)
    cnt = out_df.groupby("player")["game_no"].max()
    print("rows:", len(out_df), "| players:", out_df["player"].nunique())
    print("games-per-player: median %d | >=60: %d | >=100: %d" %
          (cnt.median(), (cnt >= 60).sum(), (cnt >= 100).sum()))
    print("date range:", out_df["date"].min(), "->", out_df["date"].max())
    print("saved", out)


if __name__ == "__main__":
    main()
