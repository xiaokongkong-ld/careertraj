"""少标签 scratch 臂：同输入、同球员子样本、同标签预算下从零训练序列模型。

与 fig_fewlabel_t3 完全相同的球员级抽样（rng=default_rng(0)，复刻其随机数
消耗顺序：frac<1 时先抽 keep_p，再为 3 个种子各做一次内验证抽样，保证
球员子集逐位一致），唯一的区别是把"冻结预训练状态 + Ridge"换成
"同架构随机初始化 + 端到端监督训练"（与 fig_grid_scratch 同协议：
2022 年样本早停，2023+ 测试，40 epoch 上限，patience 6）。

输出 results/tables/fig_fewlabel_t3_scratch.json
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score

from ..dataset import WindowTokenDataset, collate
from ..embed import build_model
from ..paths import PROCESSED_DIR, RESULTS_DIR, TABLES_DIR
from .fig6_t1_scratch import reset_model
from .fig_grid_time6mo_v18main import build_samples_time

log = logging.getLogger("fig_fewlabel_t3_scratch")

CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v18_dual_hoxp_s42_best.pt"  # 仅取架构配置
WINDOWS = PROCESSED_DIR / "fig_grid_states_windows.parquet"
LOOKBACK = 60
FRACS = [0.05, 0.10, 0.25, 1.0]
N_REP = 5
MAX_EPOCHS = 40
PATIENCE = 6


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s", device)

    samples = build_samples_time()
    samples["player_id"] = samples["player_id"].astype(str)
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_va = (year == 2022).to_numpy()
    is_te = (year >= 2023).to_numpy()
    y = samples["y"].to_numpy(dtype=np.float64)
    log.info("samples=%d train=%d val=%d test=%d",
             len(samples), is_tr.sum(), is_va.sum(), is_te.sum())

    ds = WindowTokenDataset("all", LOOKBACK, clusters=None,
                            windows_path=str(WINDOWS))
    meta = ds.windows
    row_of = {(str(p), int(k)): i for i, (p, k) in
              enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
    sample_rows = np.array([
        row_of.get((p, int(k)), -1)
        for p, k in zip(samples["player_id"], samples["ref_k"])])
    ok = sample_rows >= 0
    log.info("missing window: %d/%d", int((~ok).sum()), len(samples))

    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    tr_idx = np.where(is_tr & ok)[0]
    va_idx = np.where(is_va & ok)[0]
    te_idx = np.where(is_te & ok)[0]
    pid_all = samples["player_id"].to_numpy()
    tr_players = np.unique(pid_all[tr_idx])
    yte = y[te_idx]

    rng = np.random.default_rng(0)
    out = {"fracs": FRACS, "n_rep": N_REP, "n_test": int(len(te_idx)),
           "target": "6mo win rate", "protocol": "from-scratch, same player subsets as fig_fewlabel_t3",
           "results": {}}

    def run_one(sub):
        torch.manual_seed(0)
        model = build_model(ckpt, device)
        reset_model(model)
        head = nn.Linear(512, 1).to(device)
        ytr = y[sub]
        ymu, ysd = float(ytr.mean()), float(ytr.std() + 1e-8)
        groups = [{"params": head.parameters(), "lr": 1e-3, "weight_decay": 1e-2},
                  {"params": model.parameters(), "lr": 3e-4, "weight_decay": 1e-2}]
        opt = torch.optim.AdamW(groups)
        lossf = nn.MSELoss()
        trng = np.random.default_rng(0)

        def iterate(rows_idx, shuffle):
            idx = np.arange(len(rows_idx))
            if shuffle:
                trng.shuffle(idx)
            preds = []
            for s in range(0, len(idx), 256):
                sel = idx[s:s + 256]
                batch = collate([ds[int(sample_rows[rows_idx[i]])] for i in sel])
                yb = torch.tensor((y[rows_idx][sel] - ymu) / ysd,
                                  dtype=torch.float32, device=device).unsqueeze(1)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=device == "cuda"):
                    o = model(batch["numeric"].to(device),
                              batch["surface"].to(device),
                              batch["tier"].to(device),
                              pad_mask=batch["pad_mask"].to(device))
                    pred = head(o["state"])
                loss = lossf(pred.float(), yb)
                if shuffle:
                    opt.zero_grad(); loss.backward(); opt.step()
                preds.append(pred.detach().float().cpu().numpy().ravel() * ysd + ymu)
            return np.concatenate(preds)

        best_r2, best_state, bad = -np.inf, None, 0
        for ep in range(MAX_EPOCHS):
            model.train(); head.train()
            iterate(sub, True)
            model.eval(); head.eval()
            with torch.no_grad():
                pv = iterate(va_idx, False)
            r2v = r2_score(y[va_idx], pv) if len(va_idx) > 50 else -np.inf
            if r2v > best_r2:
                best_r2, bad = r2v, 0
                best_state = {"model": {k: v.clone() for k, v in model.state_dict().items()},
                              "head": {k: v.clone() for k, v in head.state_dict().items()}}
            else:
                bad += 1
            if bad >= PATIENCE:
                break
        model.load_state_dict(best_state["model"]); head.load_state_dict(best_state["head"])
        model.eval(); head.eval()
        with torch.no_grad():
            pte = iterate(te_idx, False)
        return float(r2_score(yte, pte))

    for frac in FRACS:
        runs = []
        for rep in range(N_REP):
            t0 = time.time()
            if frac >= 1.0:
                sub = tr_idx
            else:
                keep_p = set(rng.choice(tr_players,
                                        size=max(1, int(len(tr_players) * frac)),
                                        replace=False))
                sub = tr_idx[np.isin(pid_all[tr_idx], list(keep_p))]
                # 复刻 fig_fewlabel_t3 的随机数消耗：3 个种子的内验证抽样
                for _ in range(3):
                    sub_players = np.unique(pid_all[sub])
                    rng.choice(sub_players,
                               size=max(1, int(len(sub_players) * 0.9)),
                               replace=False)
            r2 = run_one(sub)
            runs.append(r2)
            log.info("frac=%.2f rep=%d n=%d R2=%.4f (%.0fs)",
                     frac, rep, len(sub), r2, time.time() - t0)
        out["results"][str(frac)] = {
            "r2_mean": float(np.mean(runs)), "r2_sd": float(np.std(runs)),
            "runs": [float(x) for x in runs]}
        log.info("frac=%.2f scratch R2=%.3f±%.3f", frac, np.mean(runs), np.std(runs))

    with open(TABLES_DIR / "fig_fewlabel_t3_scratch.json", "w") as f:
        json.dump(out, f, indent=1)
    log.info("saved fig_fewlabel_t3_scratch.json")


if __name__ == "__main__":
    main()
