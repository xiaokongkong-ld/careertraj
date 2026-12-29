"""象棋跨域验证 - 步骤3：嵌入全部窗口 + 下游评测（T3 网格镜像 / T1 里程碑镜像 / 方向误差）。

子命令：
  python chess_eval.py embed --arm damped|recon     # 全窗口嵌入 -> chess_emb_{arm}.npy
  python chess_eval.py direrr                        # 阻尼 vs 无阻尼 vs 复制 方向误差(含90/120)
  python chess_eval.py t3                            # 未来胜率网格：我们 vs 手工 vs Elo
  python chess_eval.py t1                            # 前50盘 -> 10-12月等级分里程碑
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
from careertraj.model_v6ar import CareerTrajModelV6AR  # noqa: E402

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
WINDOW = 50
NUM_CHANS = ["score", "player_elo", "opp_elo", "elo_diff", "days_gap"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_store():
    df = pd.read_parquet(ROOT / "chess_games_token.parquet")
    df = df.sort_values(["player", "game_no"], kind="mergesort").reset_index(drop=True)
    num = df[NUM_CHANS].to_numpy(dtype="float32")
    surf = df["tc_idx"].to_numpy(dtype="int64")
    tier = df["color_idx"].to_numpy(dtype="int64")
    players = df["player"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, players[1:] != players[:-1], True])
    prange = {p: (int(bounds[i]), int(bounds[i + 1]))
              for i, p in enumerate(players[bounds[:-1]])}
    return df, num, surf, tier, prange


def load_model(arm):
    ck = torch.load(ROOT / f"chess_{arm}_best.pt", map_location=DEVICE,
                    weights_only=False)
    Cls = CareerTrajModelV6AR if arm == "ar" else CareerTrajModelV6
    m = Cls(n_numeric=5, n_surface=5, n_tier=2, d_model=512,
                          n_layers=8, n_heads=8, dim_ff=2048, dropout=0.1,
                          max_len=128, proj_dim=128, days_idx=4,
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
    win = pd.read_parquet(ROOT / "chess_state_windows.parquet")
    model = load_model(arm)
    emb = embed_windows(model, num, surf, tier, prange,
                        win["player_id"].tolist(),
                        win["end_game_no"].astype(int).tolist())
    np.save(ROOT / f"chess_emb_{arm}.npy", emb)
    log.info("saved chess_emb_%s.npy %s", arm, emb.shape)


def cmd_direrr():
    """阻尼 vs 无阻尼 vs 复制：预测 EMA 方向误差（90/120 为训练外跨度）。"""
    import torch.nn.functional as F
    _, num, surf, tier, prange = load_store()
    win = pd.read_parquet(ROOT / "chess_state_windows.parquet")
    rng = np.random.default_rng(0)
    pairs = {d: [] for d in (20, 60, 90, 120)}
    for pid, g in win.groupby("player_id", sort=False):
        ends = np.sort(g["end_game_no"].to_numpy())
        eset = set(ends.tolist())
        for e in ends:
            for d in pairs:
                if e + d in eset and len(pairs[d]) < 6000:
                    pairs[d].append((pid, int(e), int(e + d)))
    for arm in ("damped", "undamped", "first"):
        model = load_model(arm)
        ck = torch.load(ROOT / f"chess_{arm}_best.pt", map_location=DEVICE,
                        weights_only=False)
        from chess_pretrain import DriftPredictor
        pred_head = DriftPredictor(128, damped=(arm == "damped"), order=(1 if arm == "first" else 2)).to(DEVICE)
        pred_head.load_state_dict(ck["predictor"])
        pred_head.eval()
        res = {}
        with torch.no_grad():
            for d, lst in pairs.items():
                idx = rng.choice(len(lst), min(3000, len(lst)), replace=False)
                sub = [lst[i] for i in idx]
                pids_a = [t[0] for t in sub]; ea = [t[1] for t in sub]
                pids_b = [t[0] for t in sub]; eb = [t[2] for t in sub]
                sa = embed_windows(model, num, surf, tier, prange, pids_a, ea)
                sb = embed_windows(model, num, surf, tier, prange, pids_b, eb)
                sa_t = torch.from_numpy(sa).to(DEVICE)[:, -128:]
                sb_t = torch.from_numpy(sb).to(DEVICE)[:, -128:]
                deltas = torch.full((len(sub),), d, device=DEVICE)
                pr = pred_head(sa_t, deltas)
                err_pred = F.mse_loss(F.normalize(pr, dim=-1),
                                      F.normalize(sb_t, dim=-1)).item()
                err_copy = F.mse_loss(F.normalize(sa_t, dim=-1),
                                      F.normalize(sb_t, dim=-1)).item()
                res[d] = {"pred": err_pred, "copy": err_copy, "n": len(sub)}
        log.info("%s: %s", arm, {d: {k: round(v, 6) if isinstance(v, float) else v
                                     for k, v in r.items()} for d, r in res.items()})
        (ROOT / f"chess_direrr_{arm}.json").write_text(json.dumps(res, indent=1))


def _hand_features(df_rows):
    """last-50 盘手工特征（输入为某球员截至参照点的最后 50 行）。"""
    sc = df_rows["score"].to_numpy()
    el = df_rows["player_elo"].to_numpy()
    od = df_rows["elo_diff"].to_numpy()
    dg = df_rows["days_gap"].to_numpy()
    return np.array([
        sc.mean(), sc[-10:].mean(), sc[-20:].mean(),
        el[-1], od.mean(), el[-10:].mean() - el[-20:-10].mean() if len(el) >= 20 else 0.0,
        sc[-10:].mean() - sc[-50:-40].mean() if len(sc) >= 50 else 0.0,
        dg.mean(), (df_rows["color_idx"] == 1).mean(),
        (df_rows["tc_idx"] == 0).mean(), (df_rows["tc_idx"] == 1).mean(),
    ], np.float32)


def cmd_t3(arm="damped"):
    """看 50 盘、预测未来 10/20/40 盘实际得分率。train 参照点 <=9/30，test = 10-11 月。"""
    df, num, surf, tier, prange = load_store()
    win = pd.read_parquet(ROOT / "chess_state_windows.parquet")
    emb = np.load(ROOT / f"chess_emb_{arm}.npy")
    win = win.reset_index(drop=True)
    assert len(win) == len(emb)
    # 未来得分率标签：参照点之后 d 盘的 score 均值（原始分数需反归一化 -> 用原始表）
    raw = pd.read_parquet(ROOT / "chess_player_games_2021.parquet")
    raw = raw[raw["player"].isin(set(win["player_id"]))]
    raw = raw.sort_values(["player", "date"], kind="mergesort")
    raw["game_no"] = raw.groupby("player").cumcount() + 1
    score_raw = raw["score"].to_numpy()
    players_raw = raw["player"].to_numpy()
    b = np.flatnonzero(np.r_[True, players_raw[1:] != players_raw[:-1], True])
    raw_range = {p: (int(b[i]), int(b[i + 1]))
                 for i, p in enumerate(players_raw[b[:-1]])}

    def future_mean(pid, end, d):
        lo, hi = raw_range[pid]
        seg = score_raw[lo + end: lo + end + d]
        return seg.mean() if len(seg) == d else np.nan

    from sklearn.linear_model import Ridge
    results = {}
    for d in (10, 20, 40):
        # 测试参照点：结束于 10/01-11/20，且未来 d 盘齐全
        te_mask = (win["end_date"] > "2021-09-30") & (win["end_date"] <= "2021-11-20")
        tr_mask = win["end_date"] <= "2021-09-30"
        te_idx = np.flatnonzero(te_mask.to_numpy())
        tr_idx = np.flatnonzero(tr_mask.to_numpy())
        rng = np.random.default_rng(0)
        te_idx = rng.choice(te_idx, min(20000, len(te_idx)), replace=False)
        tr_idx = rng.choice(tr_idx, min(120000, len(tr_idx)), replace=False)
        def labels(idxs):
            return np.array([future_mean(win["player_id"].iat[i],
                                         int(win["end_game_no"].iat[i]), d)
                             for i in idxs])
        ytr, yte = labels(tr_idx), labels(te_idx)
        ok_tr, ok_te = ~np.isnan(ytr), ~np.isnan(yte)
        # 手工特征
        def hand(idxs):
            H = []
            for i in idxs:
                pid = win["player_id"].iat[i]
                e = int(win["end_game_no"].iat[i])
                lo, _ = prange[pid]
                H.append(_hand_features(
                    df.__getitem__(slice(lo + e - 50, lo + e)) if False else
                    pd.DataFrame({"score": num[lo + e - 50:lo + e, 0],
                                  "player_elo": num[lo + e - 50:lo + e, 1],
                                  "elo_diff": num[lo + e - 50:lo + e, 3],
                                  "days_gap": num[lo + e - 50:lo + e, 4],
                                  "color_idx": tier[lo + e - 50:lo + e],
                                  "tc_idx": surf[lo + e - 50:lo + e]})))
            return np.array(H)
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
    (ROOT / f"chess_t3_{arm}.json").write_text(json.dumps(results, indent=1))


def cmd_t1(arm="damped"):
    """前 50 盘 -> 10-12 月是否达到等级分里程碑（1800/2000/2200）。"""
    df, num, surf, tier, prange = load_store()
    emb = np.load(ROOT / f"chess_emb_{arm}.npy")
    win = pd.read_parquet(ROOT / "chess_state_windows.parquet").reset_index(drop=True)
    raw = pd.read_parquet(ROOT / "chess_player_games_2021.parquet")
    raw = raw.sort_values(["player", "date"], kind="mergesort")
    raw["game_no"] = raw.groupby("player").cumcount() + 1
    splits = json.loads((ROOT / "chess_splits.json").read_text())
    # 每名球员：前 50 盘窗口（须在 9/30 前结束）+ 10-12 月最高 player_elo
    first50 = win[win["end_game_no"] == 50].set_index("player_id")
    rows = []
    for pid, g in raw.groupby("player", sort=False):
        if pid not in first50.index:
            continue
        if first50.loc[pid, "end_date"] > "2021-09-30":
            continue
        fut = g[g["date"] > "2021-09-30"]
        if len(fut) < 5:
            continue
        rows.append((pid, fut["player_elo"].max()))
    lab = pd.DataFrame(rows, columns=["player", "peak_elo"]).set_index("player")
    log.info("t1 pool: %d players, peak_elo quantiles: %s", len(lab),
             lab["peak_elo"].quantile([0.5, 0.75, 0.9, 0.95]).round(0).to_dict())
    # 严格取每名棋手 end_game_no==50 的前 50 盘窗口（窗口文件含滑动窗口，
    # 直接 dict 覆盖会错取最后一窗，造成未来泄漏）
    _w50 = win[win["end_game_no"] == 50]
    idx_in_win = dict(zip(_w50["player_id"], _w50.index))
    recs = []
    for pid, peak in lab["peak_elo"].items():
        wrow = first50.loc[pid]
        wi = idx_in_win[pid]
        if int(wrow["end_game_no"]) != 50:
            continue
        # 该行即前 50 盘窗口（end_game_no=50 每名球员只出现一次）
        recs.append((pid, wi, peak))
    pids = [r[0] for r in recs]
    wis = np.array([r[1] for r in recs])
    peaks = np.array([r[2] for r in recs])
    E = emb[wis]
    H = []
    for pid in pids:
        lo, _ = prange[pid]
        H.append(_hand_features(pd.DataFrame({
            "score": num[lo:lo + 50, 0], "player_elo": num[lo:lo + 50, 1],
            "elo_diff": num[lo:lo + 50, 3], "days_gap": num[lo:lo + 50, 4],
            "color_idx": tier[lo:lo + 50], "tc_idx": surf[lo:lo + 50]})))
    H = np.array(H)
    split_of = {p: s for s in ("train", "val", "test") for p in splits[s]}
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    out = {}
    for thr in (2500, 2600, 2700):
        y = (peaks >= thr).astype(int)
        r = {"n": int(len(y)), "n_pos": int(y.sum())}
        for name, X, clf in (
            ("ours", E, ExtraTreesClassifier(500, n_jobs=-1)),
            ("hand", H, ExtraTreesClassifier(500, n_jobs=-1)),
            ("elo", H[:, [3]], LogisticRegression(max_iter=1000)),
        ):
            tr = np.array([split_of[p] == "train" for p in pids])
            te = np.array([split_of[p] != "train" for p in pids])
            clf.fit(X[tr], y[tr])
            r[name] = float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
        out[str(thr)] = r
        log.info("t1 thr=%d n=%d pos=%d: %s", thr, r["n"], r["n_pos"],
                 {k: round(v, 4) for k, v in r.items() if k not in ("n", "n_pos")})
    (ROOT / f"chess_t1_{arm}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "direrr", "t3", "t1"])
    ap.add_argument("--arm", default="damped")
    a = ap.parse_args()
    {"embed": lambda: cmd_embed(a.arm), "direrr": cmd_direrr,
     "t3": lambda: cmd_t3(a.arm), "t1": lambda: cmd_t1(a.arm)}[a.cmd]()
