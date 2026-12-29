"""决胜实验臂 A（T3 网格任务）：同架构 from-scratch 端到端监督训练。

与预训练臂的唯一差别：编码器随机初始化（不加载预训练权重），只用下游标签训练。
协议与 fig_grid_ablation 完全一致：相同样本点 (player, ref_k)、<=2021 训练、
2022 年样本早停、2023+ 测试、逐 bin 单独训练。架构与 v16 臂相同（arch v6）。

输出：
  results/tables/fig_grid_scratch.json            各 bin 测试 R2
  results/tables/fig_grid_scratch_preds.npz       测试集逐样本预测（供配对 bootstrap）
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader, Subset

from ..dataset import WindowTokenDataset, collate
from ..embed import build_model
from ..paths import PROCESSED_DIR, RESULTS_DIR, TABLES_DIR
from .fig6_t1_scratch import reset_model
from .fig_grid_history_horizon import BINS, build_samples

log = logging.getLogger("fig_grid_scratch")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v15_dyn_full_best.pt"  # 仅取架构配置
WINDOWS = PROCESSED_DIR / "fig_grid_states_windows.parquet"
LOOKBACK = 60


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s", device)

    samples = build_samples()
    samples["player_id"] = samples["player_id"].astype(str)
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_va = (year == 2022).to_numpy()
    is_te = (year >= 2023).to_numpy()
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
    missing = int((sample_rows < 0).sum())
    if missing:
        log.warning("%d/%d samples missing window", missing, len(samples))

    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    out = {"n_train": int(is_tr.sum()), "n_test": int(is_te.sum()),
           "bins": [f"{a}-{b}" for a, b in BINS], "models": {}}
    pred_store = {}

    for bi, (a, b) in enumerate(BINS):
        key = f"{a}-{b}"
        y = samples[f"y{bi}"].to_numpy(dtype=np.float64)
        ok = (sample_rows >= 0)
        tr = np.where(is_tr & ok)[0]
        va = np.where(is_va & ok)[0]
        te = np.where(is_te & ok)[0]
        t0 = time.time()

        torch.manual_seed(0)
        model = build_model(ckpt, device)
        reset_model(model)
        head = nn.Linear(512, 1).to(device)

        ytr = y[tr]
        ymu, ysd = float(ytr.mean()), float(ytr.std() + 1e-8)
        groups = [{"params": head.parameters(), "lr": 1e-3, "weight_decay": 1e-2},
                  {"params": model.parameters(), "lr": 3e-4, "weight_decay": 1e-2}]
        opt = torch.optim.AdamW(groups)
        lossf = nn.MSELoss()
        rng = np.random.default_rng(0)

        def iterate(rows_idx, ys, shuffle):
            idx = np.arange(len(rows_idx))
            if shuffle:
                rng.shuffle(idx)
            preds, tot, nb = [], 0.0, 0
            for s in range(0, len(idx), 256):
                sel = idx[s:s + 256]
                batch = collate([ds[int(sample_rows[rows_idx[i]])] for i in sel])
                yb = torch.tensor((ys[sel] - ymu) / ysd,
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
                preds.append((pred.detach().float().cpu().numpy().ravel()) * ysd + ymu)
                tot += float(loss) * len(sel); nb += len(sel)
            return np.concatenate(preds), tot / max(nb, 1)

        best_r2, best_state, bad = -np.inf, None, 0
        for ep in range(40):
            model.train(); head.train()
            _, tr_loss = iterate(tr, ytr, True)
            model.eval(); head.eval()
            with torch.no_grad():
                pv, _ = iterate(va, y[va], False)
            r2v = r2_score(y[va], pv) if len(va) > 50 else -tr_loss
            if r2v > best_r2:
                best_r2, bad = r2v, 0
                best_state = {"model": {k: v.clone() for k, v in model.state_dict().items()},
                              "head": {k: v.clone() for k, v in head.state_dict().items()}}
            else:
                bad += 1
            log.info("bin %s ep%d trainMSE=%.4f valR2=%.4f best=%.4f",
                     key, ep, tr_loss, r2v, best_r2)
            if bad >= 6:
                break

        model.load_state_dict(best_state["model"]); head.load_state_dict(best_state["head"])
        model.eval(); head.eval()
        with torch.no_grad():
            pte, _ = iterate(te, y[te], False)
        r2 = r2_score(y[te], pte)
        out["models"][key] = {"scratch": {"r2": float(r2)}}
        pred_store[f"pred_{key}"] = pte.astype(np.float32)
        pred_store[f"yte_{key}"] = y[te].astype(np.float32)
        pred_store[f"player_{key}"] = samples["player_id"].to_numpy()[te]
        log.info("bin %s scratch test R2=%.4f (%ds)", key, r2, time.time() - t0)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / "fig_grid_scratch.json", "w") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(TABLES_DIR / "fig_grid_scratch_preds.npz", **pred_store)
    log.info("saved fig_grid_scratch.json / fig_grid_scratch_preds.npz")


if __name__ == "__main__":
    main()
