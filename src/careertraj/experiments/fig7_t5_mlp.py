"""Fig 7 / T5-MLP：比赛级预测的非线性头。

输入：[state_A-state_B, state_A⊙state_B, elo_diff, H2H(5), 上下文] -> 小 MLP。
镜像增强：以 0.5 概率交换 A/B 并翻转标签，保证 head 对阵序对称。
早停：val(2022) logloss。评估口径与 fig7_t5.py 完全一致（ok 覆盖率子集）。

用法：
  python -m careertraj.experiments.fig7_t5_mlp --lookback 3 --epochs 60
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from ..paths import PROCESSED_DIR, TABLES_DIR
from .fig7_t5 import H2H_COLS, load_embeddings, states_for

log = logging.getLogger("fig7_t5_mlp")


class MLPHead(nn.Module):
    def __init__(self, d_in: int, hidden: int = 128, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 4), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 4, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches.parquet")
    z = np.load(PROCESSED_DIR / "fig7_t5_cache.npz", allow_pickle=True)
    h2h_f = np.nan_to_num(z["h2h"].astype(np.float32))
    zs = np.load(PROCESSED_DIR / "fig7_t5_states.npz")
    ok = zs["ok"]
    y = matches["A_won"].to_numpy().astype(np.float32)
    year = matches["date"].dt.year
    is_tr = (year <= 2021).to_numpy() & ok
    is_va = (year == 2022).to_numpy() & ok
    is_te = (year >= 2023).to_numpy() & ok

    ctx = pd.get_dummies(matches[["surface", "tier"]].fillna("NA")).astype(np.float32)
    ctx["is_bo5"] = (matches["best_of"] == 5).astype(np.float32)
    ctx_f = ctx.to_numpy()
    elo_f = matches[["elo_diff"]].to_numpy().astype(np.float32)

    log.info("compute states L%d ...", args.lookback)
    X, by_player = load_embeddings()
    d = X.shape[1]
    SA = np.zeros((len(matches), d), dtype=np.float32)
    SB = np.zeros_like(SA)
    for i, r in enumerate(matches.itertuples()):
        if not ok[i]:
            continue
        SA[i] = states_for(by_player, X, r.A, int(r.kA), args.lookback)
        SB[i] = states_for(by_player, X, r.B, int(r.kB), args.lookback)

    # 特征归一化（只在 train 上 fit）；不用乘积项（512 维噪声积淹没信号）
    D = SA - SB
    extras = np.hstack([elo_f, h2h_f, ctx_f])
    tr_idx = np.where(is_tr)[0]
    mu, sd = D[tr_idx].mean(0), D[tr_idx].std(0) + 1e-6
    muE, sdE = extras[tr_idx].mean(0), extras[tr_idx].std(0) + 1e-6
    D = (D - mu) / sd
    extras = (extras - muE) / sdE

    def make_X(idx, swap):
        sA = SA[idx].copy(); sB = SB[idx].copy()
        sA[swap], sB[swap] = SB[idx][swap], SA[idx][swap]
        dD = (sA - sB - mu) / sd
        return np.hstack([dD, extras[idx]])

    rng = np.random.default_rng(42)
    d_in = d + extras.shape[1]
    va_idx = np.where(is_va)[0]
    te_idx = np.where(is_te)[0]
    Xva = torch.tensor(make_X(va_idx, np.zeros(len(va_idx), bool)), device=device)
    Xte = torch.tensor(make_X(te_idx, np.zeros(len(te_idx), bool)), device=device)
    yva = y[va_idx]
    yte = y[te_idx]

    results = []
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        model = MLPHead(d_in).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3e-2)
        lossf = nn.BCEWithLogitsLoss()
        best, best_state, bad = np.inf, None, 0
        for ep in range(args.epochs):
            model.train()
            perm = rng.permutation(tr_idx)
            for s in range(0, len(perm), 1024):
                idx = perm[s:s + 1024]
                swap = rng.random(len(idx)) < 0.5
                xb = torch.tensor(make_X(idx, swap), device=device)
                yb = torch.tensor(np.where(swap, 1 - y[idx], y[idx]),
                                  dtype=torch.float32, device=device)
                loss = lossf(model(xb), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                pva = torch.sigmoid(model(Xva)).cpu().numpy()
            ll = log_loss(yva, np.clip(pva, 1e-7, 1 - 1e-7))
            if ll < best:
                best, bad = ll, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pte = torch.sigmoid(model(Xte)).cpu().numpy()
        pte = np.clip(pte, 1e-7, 1 - 1e-7)
        row = {"seed": seed, "best_val_logloss": float(best),
               "test_logloss": float(log_loss(yte, pte)),
               "test_auc": float(roc_auc_score(yte, pte)),
               "test_brier": float(brier_score_loss(yte, pte)),
               "test_acc": float(((pte > 0.5).astype(int) == yte).mean())}
        results.append(row)
        log.info("seed%d: %s", seed, row)

    out = {"lookback": args.lookback, "runs": results,
           "mean_test_auc": float(np.mean([r["test_auc"] for r in results])),
           "mean_test_logloss": float(np.mean([r["test_logloss"] for r in results]))}
    (TABLES_DIR / "fig7_t5_mlp.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
