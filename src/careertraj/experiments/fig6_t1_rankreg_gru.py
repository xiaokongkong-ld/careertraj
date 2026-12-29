"""T1-REG 加强版：基座 + 时序 GRU 头做生涯最高排名回归。

与 fig6_t1_finetune 同架构同协议，差别仅在：
- 目标 = log(生涯最佳排名)（训练折内 z-score 标准化），损失 = MSE；
- early stopping 用验证折 Spearman；评估 = pooled OOF 的 Spearman / R2(log) / MAE(log) / MedAE(rank)。

用法：
  python -m careertraj.experiments.fig6_t1_rankreg_gru \
      --ckpt results/checkpoints/pretrain_v9_best.pt \
      --windows-name state_windows_2005_v2.parquet --modes freeze last2 --aug 0
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from ..embed import build_model
from ..paths import RESULTS_DIR, TABLES_DIR
from .fig6_t1 import build_labels
from .fig6_t1_finetune import (PlayerWindowDataset, TemporalHead,
                               collate_players, forward_states, set_trainable)

log = logging.getLogger("fig6_t1_rankreg_gru")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v9_best.pt"


@torch.no_grad()
def predict_vals(model, head, data: PlayerWindowDataset, players: list[str],
                 device: str, batch_size: int = 16) -> np.ndarray:
    model.eval(); head.eval()
    preds = np.zeros(len(players), dtype=float)
    for s in range(0, len(players), batch_size):
        chunk = players[s:s + batch_size]
        batch = collate_players([(data.items(p), 0.0) for p in chunk],
                                augment=False, rng=np.random.default_rng(0))
        H, wmask = forward_states(model, batch, device, augment=False)
        preds[s:s + len(chunk)] = head(H, wmask).cpu().numpy()
    return preds


def train_one_fold(model, head, data, tr_players, ytr, device, mode, augment,
                   seed, max_epochs: int = 60, patience: int = 12,
                   lr_base: float | None = None):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(tr_players))
    strata = pd.qcut(ytr, 10, labels=False, duplicates="drop")
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=seed,
                                      stratify=strata)
    tr_p = [tr_players[i] for i in tr_idx]
    va_p = [tr_players[i] for i in va_idx]
    y_tr_raw = ytr[tr_idx]; y_va_raw = ytr[va_idx]
    mu, sd = float(y_tr_raw.mean()), float(y_tr_raw.std() + 1e-9)
    y_tr = (y_tr_raw - mu) / sd

    set_trainable(model, mode)
    base_params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": head.parameters(), "lr": 1e-3, "weight_decay": 1e-2}]
    if base_params:
        lr_b = lr_base if lr_base is not None else (1e-5 if mode != "full" else 3e-6)
        groups.append({"params": base_params, "lr": lr_b, "weight_decay": 1e-2})
    opt = torch.optim.AdamW(groups)
    lossf = nn.MSELoss()

    best_rho, best_state, bad = -np.inf, None, 0
    for ep in range(max_epochs):
        model.train(); head.train()
        order = rng.permutation(len(tr_p))
        for s in range(0, len(order), 16):
            sel = order[s:s + 16]
            batch = collate_players([(data.items(tr_p[i]), float(y_tr[i])) for i in sel],
                                    augment=augment, rng=rng)
            H, wmask = forward_states(model, batch, device, augment=augment)
            loss = lossf(head(H, wmask), batch["y"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(head.parameters()) + base_params, 1.0)
            opt.step()
        p_va = predict_vals(model, head, data, va_p, device) * sd + mu
        rho = spearmanr(y_va_raw, p_va).statistic
        if rho > best_rho:
            best_rho, bad = rho, 0
            best_state = (copy.deepcopy(model.state_dict()),
                          copy.deepcopy(head.state_dict()))
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state[0]); head.load_state_dict(best_state[1])
    return model, head, best_rho, mu, sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["freeze", "last2"])
    ap.add_argument("--aug", nargs="+", type=int, default=[0])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", default="fig6_t1_rankreg_gru.json")
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--window-end", type=int, default=None)
    ap.add_argument("--max-windows", type=int, default=7)
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s", device)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ck_tag = next((t for t in ("v9", "v8", "v7", "v6", "v5") if t in args.ckpt), "v2")
    if args.tag:
        ck_tag += f"_{args.tag}"
    data = PlayerWindowDataset(ckpt["cfg"]["data"]["window_size"],
                               window_end=args.window_end,
                               max_windows=args.max_windows,
                               windows_name=args.windows_name)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]
    log.info("players with windows: %d", len(players))

    y = np.log(lab["best_rank"].to_numpy(dtype=float))
    best_rank = lab["best_rank"].to_numpy(dtype=float)
    strata = pd.qcut(y, 10, labels=False, duplicates="drop")

    results = {"n_players": len(players), "target": "log(best_rank)",
               "modes": args.modes, "aug": args.aug, "repeats": args.repeats,
               "models": {}}
    d_model = ckpt["cfg"]["model"]["d_model"]
    for mode in args.modes:
        for aug in args.aug:
            oof = np.zeros(len(players)); cnt = np.zeros(len(players), dtype=int)
            for r in range(args.repeats):
                skf = StratifiedKFold(5, shuffle=True,
                                      random_state=int(rng.integers(0, 2**31 - 1)))
                for fold, (tr, te) in enumerate(skf.split(np.zeros(len(players)), strata)):
                    model = build_model(ckpt, device)
                    head = TemporalHead(d_model=d_model).to(device)
                    tr_p = [players[i] for i in tr]
                    t0 = time.time()
                    model, head, inner_rho, mu, sd = train_one_fold(
                        model, head, data, tr_p, y[tr], device, mode, bool(aug),
                        seed=int(rng.integers(0, 2**31 - 1)))
                    p = predict_vals(model, head, data, [players[i] for i in te],
                                     device) * sd + mu
                    oof[te] += p; cnt[te] += 1
                    log.info("%s aug=%d r%d f%d | inner rho %.4f | %.0fs",
                             mode, int(aug), r, fold, inner_rho, time.time() - t0)
            p = oof / cnt
            rho = float(spearmanr(y, p).statistic)
            r2 = float(r2_score(y, p))
            mae_log = float(mean_absolute_error(y, p))
            medae = float(np.median(np.abs(np.exp(p) - best_rank)))
            key = f"{mode}_aug{aug}_{ck_tag}"
            results["models"][key] = {"spearman": rho, "r2_log": r2,
                                      "mae_log": mae_log, "medae_rank": medae}
            np.save(TABLES_DIR / f"fig6_t1_rankreg_gru_{key}.npy", p)
            log.info("== %s Spearman %.4f | R2 %.4f | MAE %.4f | MedAE %.1f",
                     key, rho, r2, mae_log, medae)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / args.out).write_text(json.dumps(results, indent=1))
    print(json.dumps(results["models"], indent=1))


if __name__ == "__main__":
    main()
