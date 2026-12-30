"""围棋跨域验证 - 步骤2：token 化 + 状态窗口 + 划分（镜像象棋 build_windows）。

输入 go_matches.parquet
输出：
  go_games_token.parquet    每盘 token（归一化数值 + 类别索引 + opp_idx）
  go_state_windows.parquet  50 盘窗口（stride 10，end_game_no/end_date）
  go_splits.json            棋手哈希 8:1:1（仅盘数 >= MIN_GAMES）
  go_token_scaler.json      z-score（仅 train 棋手拟合）
  go_opp_vocab.json         对手词表
  go_tour_vocab.json        赛事词表
协议：预训练仅用窗口结束日 <= 2021-12-31 的窗口。
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WINDOW = 50
STRIDE = 10
MIN_GAMES = 60
PRETRAIN_END = "2021-12-31"
OPP_VOCAB_CAP = 20000
TOUR_VOCAB_CAP = 200

NUM_CHANS = ["won", "player_elo", "opp_elo", "elo_diff", "days_gap",
             "player_rank", "opp_rank"]


def main():
    df = pd.read_parquet(ROOT / "go_matches.parquet")
    df = df.sort_values(["player", "date", "game_no"],
                        kind="mergesort").reset_index(drop=True)
    df["game_no"] = df.groupby("player").cumcount() + 1

    cnt = df.groupby("player")["game_no"].max()
    elig = cnt[cnt >= MIN_GAMES].index
    df = df[df["player"].isin(elig)].copy()

    def h(p):
        return int(hashlib.md5(p.encode()).hexdigest(), 16) % 10
    players = sorted(elig)
    splits = {"train": [], "val": [], "test": []}
    for p in players:
        r = h(p)
        splits["train" if r < 8 else ("val" if r == 8 else "test")].append(p)
    (ROOT / "go_splits.json").write_text(json.dumps(splits))
    print({k: len(v) for k, v in splits.items()})

    top_opp = df["opp"].value_counts().head(OPP_VOCAB_CAP).index
    opp_vocab = {o: i + 1 for i, o in enumerate(top_opp)}
    df["opp_idx"] = df["opp"].map(opp_vocab).fillna(0).astype("int64")
    (ROOT / "go_opp_vocab.json").write_text(json.dumps({"vocab": opp_vocab}))

    top_tour = df["tour"].value_counts().head(TOUR_VOCAB_CAP).index
    tour_vocab = {t: i + 1 for i, t in enumerate(top_tour)}
    df["tour_idx"] = df["tour"].map(tour_vocab).fillna(0).astype("int64")
    (ROOT / "go_tour_vocab.json").write_text(
        json.dumps({"vocab": tour_vocab}))

    # z-score 归一化（仅 train 球员、且只用语料截止日前的对局拟合；
    # 此前按全部日期拟合会让截止后分布信息渗入归一化常数，审稿意见 Maj3）
    tr = (df["player"].isin(set(splits["train"]))
          & (df["date"] <= PRETRAIN_END))
    scaler = {}
    for c in NUM_CHANS:
        v = df.loc[tr, c].to_numpy(dtype="float64")
        mu = float(np.nanmean(v))
        sd = float(np.nanstd(v))
        scaler[c] = {"mean": mu, "std": sd if sd > 1e-12 else 1.0}
        df[c] = (df[c].astype("float64") - mu) / scaler[c]["std"]
    (ROOT / "go_token_scaler.json").write_text(json.dumps(
        {"channels": NUM_CHANS, "params": scaler}))
    df.to_parquet(ROOT / "go_games_token.parquet")

    rows = []
    for pid, g in df.groupby("player", sort=False):
        n = len(g)
        dates = g["date"].to_numpy()
        for end in range(WINDOW, n + 1, STRIDE):
            rows.append((pid, end, dates[end - 1]))
    win = pd.DataFrame(rows, columns=["player_id", "end_game_no", "end_date"])
    win["window_id"] = [f"w{i}" for i in range(len(win))]
    win.to_parquet(ROOT / "go_state_windows.parquet")
    pre = win[win["end_date"] <= PRETRAIN_END]
    print(f"windows total {len(win)} | pretrain(<= {PRETRAIN_END}) {len(pre)}")
    print(f"games token table {len(df)} rows, {df['player'].nunique()} players")


if __name__ == "__main__":
    main()
