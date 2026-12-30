"""象棋跨域验证 - 步骤1：构建 token 化比赛表 + 状态窗口 + 划分。

输入 chess_player_games_2021.parquet（1,863 万条棋手-对局）
输出（domains/chess/）：
  chess_games_token.parquet   每场对局的 token（归一化数值 + 类别索引）
  chess_state_windows.parquet 50 盘窗口（stride 10，end_game_no/end_date）
  chess_splits.json           球员哈希 8:1:1（仅窗口数达标的球员）
  chess_token_scaler.json     z-score 参数（仅 train 球员拟合）

协议：预训练仅用窗口结束日 <= 2021-09-30 的窗口（下游 10-12 月严格前瞻）。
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
PRETRAIN_END = "2021-09-30"
TC_VOCAB = ["bullet", "blitz", "rapid", "classical", "unknown"]
OPP_VOCAB_CAP = 20000

NUM_CHANS = ["score", "player_elo", "opp_elo", "elo_diff", "days_gap"]


def main():
    df = pd.read_parquet(ROOT / "chess_player_games_2021.parquet")
    df = df[df["date"].str.len() == 10].copy()
    df = df.sort_values(["player", "date"], kind="mergesort").reset_index(drop=True)
    # 球员内对局序号与日期差
    df["game_no"] = df.groupby("player").cumcount() + 1
    d = pd.to_datetime(df["date"])
    df["days_gap"] = d.groupby(df["player"]).diff().dt.days.fillna(0).clip(0, 60)
    df["elo_diff"] = df["player_elo"] - df["opp_elo"]
    df["tc_idx"] = df["tc"].map(
        lambda t: TC_VOCAB.index(t) if t in TC_VOCAB else len(TC_VOCAB) - 1)
    df["color_idx"] = (df["color"] == "W").astype("int64")

    # 球员筛选 + 哈希 8:1:1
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
    (ROOT / "chess_splits.json").write_text(json.dumps(splits))
    print({k: len(v) for k, v in splits.items()})

    # 对手词表（全语料 top-N）
    top_opp = df["opponent"].value_counts().head(OPP_VOCAB_CAP).index
    opp_vocab = {o: i + 1 for i, o in enumerate(top_opp)}
    df["opp_idx"] = df["opponent"].map(opp_vocab).fillna(0).astype("int64")
    (ROOT / "chess_opp_vocab.json").write_text(json.dumps({"vocab": opp_vocab}))

    # z-score 归一化（仅 train 球员、且只用语料截止日前的对局拟合；
    # 此前按全部日期拟合会让截止后分布信息渗入归一化常数，审稿意见 Maj3）
    tr = (df["player"].isin(set(splits["train"]))
          & (df["date"] <= PRETRAIN_END))
    scaler = {}
    for c in NUM_CHANS:
        v = df.loc[tr, c].to_numpy(dtype="float64")
        mu, sd = float(np.nanmean(v)), float(np.nanstd(v))
        scaler[c] = {"mean": mu, "std": sd if sd > 1e-12 else 1.0}
        df[c] = (df[c].astype("float64") - mu) / scaler[c]["std"]
    (ROOT / "chess_token_scaler.json").write_text(json.dumps(
        {"channels": NUM_CHANS, "params": scaler}))
    df.to_parquet(ROOT / "chess_games_token.parquet")

    # 状态窗口（50 盘，stride 10；记录结束日期用于时间截断）
    rows = []
    for pid, g in df.groupby("player", sort=False):
        n = len(g)
        dates = g["date"].to_numpy()
        for end in range(WINDOW, n + 1, STRIDE):
            rows.append((pid, end, dates[end - 1]))
    win = pd.DataFrame(rows, columns=["player_id", "end_game_no", "end_date"])
    win["window_id"] = [f"w{i}" for i in range(len(win))]
    win.to_parquet(ROOT / "chess_state_windows.parquet")
    pre = win[win["end_date"] <= PRETRAIN_END]
    print(f"windows total {len(win)} | pretrain(<= {PRETRAIN_END}) {len(pre)}")
    print(f"games token table {len(df)} rows, {df['player'].nunique()} players")


if __name__ == "__main__":
    main()
