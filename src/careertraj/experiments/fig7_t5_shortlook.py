"""T5 短回望变体：用交手前最近 N 场（N=5/10）的即时状态嵌入预测单场胜负。

与 fig7_t5 的差异：state 不再取自 60 场窗口，而是把"本场之前最近 N 场"
直接过 v9 编码器得到即时 form 嵌入。特征 = [stateA-stateB] + H2H(5) +
场地/级别 one-hot（不含 Elo）。同时间划分（train<=2021/val 2022/test 2023+），
在 v9 版 test_ok 掩码上评估，与主表同口径。

用法：
  CAREERTRAJ_EMB_TAG=pretrain_v9_best \
  python -m careertraj.experiments.fig7_t5_shortlook --lookbacks 5 10
"""
from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from ..dataset import WindowTokenDataset, collate
from ..embed import build_model
from ..paths import PROCESSED_DIR, RESULTS_DIR, TABLES_DIR
from .fig7_t5 import H2H_COLS
from .fig7_t5_finetune import surface_elo_diff

log = logging.getLogger("fig7_t5_shortlook")

CKPT = RESULTS_DIR / "checkpoints" / os.environ.get(
    "CAREERTRAJ_SHORTLOOK_CKPT", "pretrain_v9_best.pt")


def encode_short_windows(matches: pd.DataFrame, lookback: int, tag: str):
    """对所有 T5 比赛的双方，编码 end=k-1 的最近 lookback 场。"""
    npy = PROCESSED_DIR / f"fig7_t5_shortlook_{tag}.npy"
    meta_p = PROCESSED_DIR / f"fig7_t5_shortlook_{tag}_meta.parquet"
    if npy.exists() and meta_p.exists():
        log.info("cache hit: %s", npy)
        return np.asarray(np.load(npy, mmap_mode="r")), pd.read_parquet(meta_p)

    a = matches[["A", "kA"]].rename(columns={"A": "player_id", "kA": "k"})
    b = matches[["B", "kB"]].rename(columns={"B": "player_id", "kB": "k"})
    both = pd.concat([a, b])
    both["end"] = both["k"] - 1
    both = both[both["end"] >= 1]
    uniq = both[["player_id", "end"]].drop_duplicates().reset_index(drop=True)
    uniq["player_id"] = uniq["player_id"].astype(str)
    uniq = uniq.rename(columns={"end": "end_career_match_no"})
    uniq["window_id"] = [f"sl{i}" for i in range(len(uniq))]
    log.info("unique (player,end) to encode: %d", len(uniq))
    tmp = PROCESSED_DIR / f"fig7_t5_shortlook_windows_{tag}.parquet"
    uniq.to_parquet(tmp, index=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    model = build_model(ckpt, device)
    ds = WindowTokenDataset("all", lookback, clusters=None, windows_path=str(tmp))
    dl = DataLoader(ds, batch_size=1024, shuffle=False, collate_fn=collate,
                    num_workers=0)
    embs = []
    with torch.no_grad():
        for i, batch in enumerate(dl):
            out = model(batch["numeric"].to(device),
                        batch["surface"].to(device),
                        batch["tier"].to(device),
                        pad_mask=batch["pad_mask"].to(device))
            embs.append(out["state"].cpu().numpy().astype("float32"))
            if i % 50 == 0:
                log.info("batch %d/%d", i, len(dl))
    X = np.concatenate(embs)
    meta = ds.windows[["window_id", "player_id", "end_career_match_no"]].copy()
    meta["player_id"] = meta["player_id"].astype(str)
    np.save(npy, X)
    meta.to_parquet(meta_p, index=False)
    log.info("saved %s %s", X.shape, npy)
    return X, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookbacks", type=int, nargs="+", default=[5, 10])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches_v2.parquet")
    for c in ("A", "B"):
        matches[c] = matches[c].astype(str)
    z = np.load(PROCESSED_DIR / "fig7_t5_cache_v2.npz", allow_pickle=True)
    h2h = pd.DataFrame(z["h2h"], columns=H2H_COLS).fillna(0.0).to_numpy()
    ok_v9 = np.load(PROCESSED_DIR / "fig7_t5_states_pretrain_v9_best.npz")["ok"]
    y = matches["A_won"].to_numpy()
    year = matches["date"].dt.year.to_numpy()
    ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(float)
    ctx["is_bo5"] = (matches["best_of"] == 5).astype(float)
    ctx = ctx.to_numpy()

    results = {}
    for N in args.lookbacks:
        tag = f"{CKPT.stem}_n{N}"
        X, meta = encode_short_windows(matches, N, tag)
        # (player,end) -> row
        key2row = {(p, e): i for i, (p, e) in
                   enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
        d = X.shape[1]
        SA = np.full((len(matches), d), np.nan, dtype="float32")
        SB = np.full((len(matches), d), np.nan, dtype="float32")
        for i, (a, ka, b, kb) in enumerate(zip(
                matches["A"], matches["kA"], matches["B"], matches["kB"])):
            ra = key2row.get((a, ka - 1))
            rb = key2row.get((b, kb - 1))
            if ra is not None:
                SA[i] = X[ra]
            if rb is not None:
                SB[i] = X[rb]
        has = ~np.isnan(SA[:, 0]) & ~np.isnan(SB[:, 0])
        log.info("N=%d: state coverage %.3f", N, has.mean())

        D = np.nan_to_num(SA - SB, nan=0.0)
        F = np.hstack([D, h2h, ctx])
        # 与主表同口径：v9 ok 掩码 & 双方都有短窗状态
        mask = ok_v9 & has
        tr = mask & (year <= 2021)
        te = mask & (year >= 2023)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf.fit(F[tr], y[tr])
        p = clf.predict_proba(F[te])[:, 1]
        auc = float(roc_auc_score(y[te], p))
        acc = float(accuracy_score(y[te], p > 0.5))
        results[f"{CKPT.stem}_shortlook{N}+h2h+ctx"] = {
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "auc": auc, "acc": acc}
        log.info("== N=%d ours(d+h2h+ctx) AUC %.4f acc %.4f (n_test %d) ==",
                 N, auc, acc, te.sum())

    out = TABLES_DIR / f"fig7_t5_shortlook_{CKPT.stem}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved %s", out)
    print(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
