"""围棋跨域验证 - 步骤3：嵌入全部窗口 + 下游评测（镜像 ufc_eval.py）。

子命令：
  python go_eval.py embed --arm damped|recon   # 全窗口嵌入 -> go_emb_{arm}.npy
  python go_eval.py direrr                      # 方向误差（10/20/40/60/90/120 盘）
  python go_eval.py t3                          # 未来胜率：我们 vs 手工 vs Elo
  python go_eval.py t1                          # 前50盘 -> 峰值Elo里程碑 + 七大头衔赛胜场
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from careertraj.model_v6 import CareerTrajModelV6  # noqa: E402

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
WINDOW = 50
NUM_CHANS = ["won", "player_elo", "opp_elo", "elo_diff", "days_gap",
             "player_rank", "opp_rank"]
PRETRAIN_END = pd.Timestamp("2021-12-31")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BIG7 = {"Kisei", "Meijin", "Honinbo", "Judan", "Tengen", "Oza", "Gosei"}


def load_store():
    df = pd.read_parquet(ROOT / "go_games_token.parquet")
    df = df.sort_values(["player", "game_no"], kind="mergesort").reset_index(drop=True)
    num = df[NUM_CHANS].to_numpy(dtype="float32")
    surf = df["color_idx"].to_numpy(dtype="int64")
    tier = df["tour_idx"].to_numpy(dtype="int64")
    players = df["player"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, players[1:] != players[:-1], True])
    prange = {p: (int(bounds[i]), int(bounds[i + 1]))
              for i, p in enumerate(players[bounds[:-1]])}
    return df, num, surf, tier, prange


def load_model(arm):
    ck = torch.load(ROOT / f"go_{arm}_best.pt", map_location=DEVICE,
                    weights_only=False)
    m = CareerTrajModelV6(n_numeric=len(NUM_CHANS), n_surface=2, n_tier=201,
                          d_model=512, n_layers=8, n_heads=8, dim_ff=2048,
                          dropout=0.1, max_len=128, proj_dim=128, days_idx=4,
                          init_half_life=15.0).to(DEVICE)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def slice_batch(num, surf, tier, prange, pids, ends):
    B = len(pids)
    x = np.zeros((B, WINDOW, len(NUM_CHANS)), np.float32)
    nm = np.ones((B, WINDOW, len(NUM_CHANS)), bool)
    sf = np.zeros((B, WINDOW), np.int64)
    tr = np.zeros((B, WINDOW), np.int64)
    pm = np.ones((B, WINDOW), bool)
    for i, (pid, e) in enumerate(zip(pids, ends)):
        lo, _ = prange[pid]
        hi = lo + e
        n = min(WINDOW, e)
        x[i, WINDOW - n:] = np.where(np.isnan(num[hi - n:hi]), 0.0,
                                     num[hi - n:hi])
        nm[i, WINDOW - n:] = np.isnan(num[hi - n:hi])
        sf[i, WINDOW - n:] = surf[hi - n:hi]
        tr[i, WINDOW - n:] = tier[hi - n:hi]
        pm[i, WINDOW - n:] = False
    return x, nm, sf, tr, pm


@torch.no_grad()
def embed_windows(model, num, surf, tier, prange, pids, ends, bs=512):
    out = np.zeros((len(pids), 512), np.float32)
    for i in range(0, len(pids), bs):
        x, nm, sf, tr, pm = slice_batch(num, surf, tier, prange,
                                        pids[i:i + bs], ends[i:i + bs])
        o = model(torch.from_numpy(x).to(DEVICE), torch.from_numpy(sf).to(DEVICE),
                  torch.from_numpy(tr).to(DEVICE),
                  pad_mask=torch.from_numpy(pm).to(DEVICE))
        out[i:i + bs] = o["state"].float().cpu().numpy()
    return out


def cmd_embed(arm):
    _, num, surf, tier, prange = load_store()
    win = pd.read_parquet(ROOT / "go_state_windows.parquet")
    model = load_model(arm)
    emb = embed_windows(model, num, surf, tier, prange,
                        win["player_id"].tolist(),
                        win["end_game_no"].astype(int).tolist())
    np.save(ROOT / f"go_emb_{arm}.npy", emb)
    log.info("saved go_emb_%s.npy %s", arm, emb.shape)


def cmd_direrr():
    """阻尼 vs 复制：方向误差（10/20/40/60 训练内 + 90/120 外推）。"""
    import torch.nn.functional as F
    _, num, surf, tier, prange = load_store()
    win = pd.read_parquet(ROOT / "go_state_windows.parquet")
    rng = np.random.default_rng(0)
    pairs = {d: [] for d in (10, 20, 40, 60, 90, 120)}
    for pid, g in win.groupby("player_id", sort=False):
        ends = np.sort(g["end_game_no"].to_numpy())
        eset = set(ends.tolist())
        for e in ends:
            for d in pairs:
                if e + d in eset and len(pairs[d]) < 6000:
                    pairs[d].append((pid, int(e), int(e + d)))
    model = load_model("damped")
    ck = torch.load(ROOT / "go_damped_best.pt", map_location=DEVICE,
                    weights_only=False)
    from go_pretrain import DriftPredictor
    pred_head = DriftPredictor(128, damped=True, order=2).to(DEVICE)
    pred_head.load_state_dict(ck["predictor"])
    pred_head.eval()
    res = {}
    with torch.no_grad():
        for d, lst in pairs.items():
            if not lst:
                continue
            idx = rng.choice(len(lst), min(3000, len(lst)), replace=False)
            sub = [lst[i] for i in idx]
            pids = [t[0] for t in sub]
            sa = embed_windows(model, num, surf, tier, prange, pids,
                               [t[1] for t in sub])
            sb = embed_windows(model, num, surf, tier, prange, pids,
                               [t[2] for t in sub])
            sa_t = torch.from_numpy(sa).to(DEVICE)[:, -128:]
            sb_t = torch.from_numpy(sb).to(DEVICE)[:, -128:]
            deltas = torch.full((len(sub),), d, device=DEVICE)
            pr = pred_head(sa_t, deltas)
            err_pred = F.mse_loss(F.normalize(pr, dim=-1),
                                  F.normalize(sb_t, dim=-1)).item()
            err_copy = F.mse_loss(F.normalize(sa_t, dim=-1),
                                  F.normalize(sb_t, dim=-1)).item()
            res[d] = {"pred": err_pred, "copy": err_copy, "n": len(sub)}
    log.info("damped: %s", {d: {k: round(v, 6) if isinstance(v, float) else v
                                for k, v in r.items()} for d, r in res.items()})
    (ROOT / "go_direrr_damped.json").write_text(json.dumps(res, indent=1))


def _hand_features(df_rows):
    """last-50 盘手工特征。"""
    sc = df_rows["won"].to_numpy()
    el = df_rows["player_elo"].to_numpy()
    od = df_rows["elo_diff"].to_numpy()
    dg = df_rows["days_gap"].to_numpy()
    return np.nan_to_num(np.array([
        sc.mean(), sc[-10:].mean(), sc[-20:].mean(),
        el[-1], od.mean(),
        el[-10:].mean() - el[-20:-10].mean(),
        sc[-10:].mean() - sc[-50:-40].mean(),
        dg.mean(),
        (df_rows["color_idx"] == 1).mean(),
        df_rows["is_big7"].mean(),
        df_rows["player_rank"].iloc[-1],
    ], np.float32))


def _hand_matrix(num, surf, tier, prange, pids, ends):
    tour_map = json.loads((ROOT / "go_tour_vocab.json").read_text())["vocab"]
    H = []
    for pid, e in zip(pids, ends):
        lo, _ = prange[pid]
        s = slice(lo + e - WINDOW, lo + e)
        t_idx = tier[s]
        inv = {v: k for k, v in tour_map.items()}
        is_big7 = np.array([1.0 if inv.get(int(t), "") in BIG7 else 0.0
                            for t in t_idx])
        H.append(_hand_features(pd.DataFrame({
            "won": num[s, 0], "player_elo": num[s, 1], "elo_diff": num[s, 3],
            "days_gap": num[s, 4], "color_idx": surf[s],
            "player_rank": num[s, 5], "is_big7": is_big7})))
    return np.array(H)


def cmd_t3(arm="damped"):
    """看 50 盘、预测未来 10/20/40 盘实际胜率。"""
    df, num, surf, tier, prange = load_store()
    win = pd.read_parquet(ROOT / "go_state_windows.parquet")
    emb = np.load(ROOT / f"go_emb_{arm}.npy")
    win = win.reset_index(drop=True)
    assert len(win) == len(emb)
    raw = pd.read_parquet(ROOT / "go_matches.parquet")
    raw = raw[raw["player"].isin(set(win["player_id"]))]
    raw = raw.sort_values(["player", "date"], kind="mergesort")
    raw["game_no"] = raw.groupby("player").cumcount() + 1
    won_raw = raw["won"].to_numpy()
    players_raw = raw["player"].to_numpy()
    b = np.flatnonzero(np.r_[True, players_raw[1:] != players_raw[:-1], True])
    raw_range = {p: (int(b[i]), int(b[i + 1]))
                 for i, p in enumerate(players_raw[b[:-1]])}

    def future_mean(pid, end, d):
        lo, hi = raw_range[pid]
        seg = won_raw[lo + end: lo + end + d]
        return seg.mean() if len(seg) == d else np.nan

    from sklearn.linear_model import Ridge
    results = {}
    for d in (10, 20, 40):
        te_mask = (win["end_date"] > PRETRAIN_END)
        tr_mask = win["end_date"] <= PRETRAIN_END
        te_idx = np.flatnonzero(te_mask.to_numpy())
        tr_idx = np.flatnonzero(tr_mask.to_numpy())
        def labels(idxs):
            return np.array([future_mean(win["player_id"].iat[i],
                                         int(win["end_game_no"].iat[i]), d)
                             for i in idxs])
        ytr, yte = labels(tr_idx), labels(te_idx)
        ok_tr, ok_te = ~np.isnan(ytr), ~np.isnan(yte)
        if ok_te.sum() < 20 or ok_tr.sum() < 50:
            log.info("t3 delta=%d: 样本不足 tr=%d te=%d", d, ok_tr.sum(), ok_te.sum())
            continue
        def hand(idxs):
            return _hand_matrix(
                num, surf, tier, prange,
                [win["player_id"].iat[i] for i in idxs],
                [int(win["end_game_no"].iat[i]) for i in idxs])
        Xtr_e, Xte_e = emb[tr_idx[ok_tr]], emb[te_idx[ok_te]]
        Htr, Hte = hand(tr_idx[ok_tr]), hand(te_idx[ok_te])
        r = {}
        for name, Xa, Xb in (("ours", Xtr_e, Xte_e),
                             ("hand", Htr, Hte),
                             ("elo", Htr[:, [3]], Hte[:, [3]])):
            clf = Ridge(1.0).fit(Xa, ytr[ok_tr])
            pred = clf.predict(Xb)
            ss = 1 - np.mean((pred - yte[ok_te]) ** 2) / np.var(yte[ok_te])
            r[name] = {"r2": float(ss), "n": int(ok_te.sum())}
        results[d] = r
        log.info("t3 delta=%d: %s", d, {k: round(v["r2"], 4) for k, v in r.items()})
    (ROOT / f"go_t3_{arm}.json").write_text(json.dumps(results, indent=1))


def cmd_t1(arm="damped"):
    """前 50 盘 -> 截止后峰值 Elo 里程碑（分位数定阈）+ 七大头衔赛胜场。"""
    df, num, surf, tier, prange = load_store()
    emb = np.load(ROOT / f"go_emb_{arm}.npy")
    win = pd.read_parquet(ROOT / "go_state_windows.parquet").reset_index(drop=True)
    raw = pd.read_parquet(ROOT / "go_matches.parquet")
    raw = raw.sort_values(["player", "date"], kind="mergesort")
    splits = json.loads((ROOT / "go_splits.json").read_text())
    first50 = win[win["end_game_no"] == WINDOW].set_index("player_id")
    rows = []
    for pid, g in raw.groupby("player", sort=False):
        if pid not in first50.index:
            continue
        if first50.loc[pid, "end_date"] > PRETRAIN_END:
            continue
        fut = g[g["date"] > PRETRAIN_END]
        if len(fut) < 5:
            continue
        big7_wins = int(((fut["tour"].isin(BIG7)) & (fut["won"] == 1)).sum())
        rows.append((pid, fut["player_elo"].max(), big7_wins))
    lab = pd.DataFrame(rows, columns=["player", "peak_elo", "big7_wins"]) \
            .set_index("player")
    log.info("t1 pool: %d players, peak_elo quantiles: %s, big7_win pos: %d",
             len(lab),
             lab["peak_elo"].quantile([0.5, 0.75, 0.9, 0.95]).round(0).to_dict(),
             int((lab["big7_wins"] >= 1).sum()))
    # 严格取每名棋手 end_game_no==WINDOW 的前 WINDOW 盘窗口（窗口文件含滑动窗口，
    # 直接 dict 覆盖会错取最后一窗，造成未来泄漏）
    _w50 = win[win["end_game_no"] == WINDOW]
    idx_in_win = dict(zip(_w50["player_id"], _w50.index))
    recs = [(pid, idx_in_win[pid], row["peak_elo"], row["big7_wins"])
            for pid, row in lab.iterrows()]
    pids = [r[0] for r in recs]
    wis = np.array([r[1] for r in recs])
    peaks = np.array([r[2] for r in recs])
    bw = np.array([r[3] for r in recs])
    E = emb[wis]
    H = _hand_matrix(num, surf, tier, prange, pids, [WINDOW] * len(pids))
    split_of = {p: s for s in ("train", "val", "test") for p in splits[s]}
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    out = {}
    qs = {"top25": 0.75, "top10": 0.90, "top5": 0.95}
    thr_of = {k: float(lab["peak_elo"].quantile(q)) for k, q in qs.items()}
    tasks = {k: (peaks >= t).astype(int) for k, t in thr_of.items()}
    tasks["big7_win"] = (bw >= 1).astype(int)
    for name, y in tasks.items():
        if y.sum() < 5 or y.sum() > len(y) - 5:
            continue
        r = {"n": int(len(y)), "n_pos": int(y.sum())}
        if name.startswith("top"):
            r["thr_elo"] = round(thr_of[name], 1)
        for mname, X, clf in (
            ("ours", E, ExtraTreesClassifier(500, n_jobs=-1)),
            ("hand", H, ExtraTreesClassifier(500, n_jobs=-1)),
            ("elo", H[:, [3]], LogisticRegression(max_iter=1000)),
        ):
            tr = np.array([split_of[p] == "train" for p in pids])
            te = np.array([split_of[p] != "train" for p in pids])
            clf.fit(X[tr], y[tr])
            r[mname] = float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
        out[name] = r
        log.info("t1 %s n=%d pos=%d: %s", name, r["n"], r["n_pos"],
                 {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})
    (ROOT / f"go_t1_{arm}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "direrr", "t3", "t1"])
    ap.add_argument("--arm", default="damped")
    a = ap.parse_args()
    {"embed": lambda: cmd_embed(a.arm), "direrr": cmd_direrr,
     "t3": lambda: cmd_t3(a.arm), "t1": lambda: cmd_t1(a.arm)}[a.cmd]()
