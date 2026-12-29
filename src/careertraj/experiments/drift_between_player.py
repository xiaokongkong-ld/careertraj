"""审稿补实验 #5a/#5b：漂移 vs 个体差异 + 表征有效秩。

5a 同一球员的跨度漂移（within-player，Δ=10..120 场）与
   同时刻不同球员之间的距离（between-player，end 相差 ±5 场内）对照，
   比值 >> 1 说明 1e-5 的漂移不是表征坍缩而是真实的慢漂移。
5b 状态矩阵的有效秩（participation ratio of singular values）与逐维方差。

输出 results/tables/drift_between_player_v11.json
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from careertraj.dataset import WindowTokenDataset, collate  # noqa: E402
from careertraj.paths import RESULTS_DIR  # noqa: E402
from careertraj.pretrain_v11 import build_model  # noqa: E402

log = logging.getLogger(__name__)
DELTAS = [10, 20, 60, 90, 120]
WS = 60
BETWEEN_K = 10          # 每个锚点匹配的异球员窗口数
BETWEEN_TOL = 5         # end_career_match_no 容差（场）
MAX_WINDOWS = 60000     # 编码上限（val 全量约 10 万，抽 6 万足够）


def encode_all(model, ds, device, batch_size=256):
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    states = []
    with torch.no_grad():
        for batch in dl:
            out = model(batch["numeric"].to(device), batch["surface"].to(device),
                        batch["tier"].to(device), pad_mask=batch["pad_mask"].to(device))
            states.append(F.normalize(out["state"], dim=-1).cpu())
    return torch.cat(states).numpy()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(RESULTS_DIR / "checkpoints" / "pretrain_v11_best.pt",
                      map_location=device, weights_only=False)
    model = build_model(ckpt["cfg"], device)
    model.load_state_dict(ckpt["model"]); model.eval()

    ds = WindowTokenDataset("val", WS, clusters=None, max_windows=MAX_WINDOWS)
    log.info("encoding %d windows ...", len(ds.windows))
    S = encode_all(model, ds, device)                      # [N, d] L2-normalized
    pids = ds.windows["player_id"].astype(str).to_numpy()
    ends = ds.windows["end_career_match_no"].to_numpy().astype(int)
    log.info("encoded: %s", S.shape)

    # ---- 5a: within-player drift ----
    rng = np.random.default_rng(0)
    within = {}
    for pid in np.unique(pids):
        idx = np.where(pids == pid)[0]
        e = ends[idx]
        pos = {int(v): i for i, v in enumerate(e)}
        for i, v in enumerate(e):
            for d in DELTAS:
                j = pos.get(int(v) + d)
                if j is None:
                    continue
                mse = float(((S[idx[i]] - S[idx[j]]) ** 2).mean())
                within.setdefault(d, []).append(mse)
    within = {d: float(np.mean(v)) for d, v in within.items()}

    # ---- 5a: between-player distance（同时刻 ±5 场）----
    order = np.argsort(ends)
    ends_s, pids_s = ends[order], pids[order]
    between = []
    n_anchor = min(20000, len(ends))
    anchors = rng.choice(len(ends), size=n_anchor, replace=False)
    for a in anchors:
        ae = ends[a]
        lo = np.searchsorted(ends_s, ae - BETWEEN_TOL)
        hi = np.searchsorted(ends_s, ae + BETWEEN_TOL, side="right")
        cand = order[lo:hi]
        cand = cand[pids[cand] != pids[a]]
        if len(cand) == 0:
            continue
        pick = rng.choice(cand, size=min(BETWEEN_K, len(cand)), replace=False)
        between.append(((S[a] - S[pick]) ** 2).mean(axis=1))
    between_mse = float(np.concatenate(between).mean())

    # ---- 5b: effective rank & per-dim variance ----
    Sc = S - S.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Sc, compute_uv=False)
    sv2 = sv ** 2
    eff_rank = float(sv2.sum() ** 2 / (sv2 ** 2).sum())
    dim_var = S.var(axis=0)
    cum = np.cumsum(sv2) / sv2.sum()

    out = {
        "n_windows": int(len(S)), "dim": int(S.shape[1]),
        "within_player_drift_mse": {str(d): within.get(d) for d in DELTAS},
        "between_player_mse": between_mse,
        "ratio_between_over_within": {str(d): (between_mse / within[d] if d in within else None)
                                      for d in DELTAS},
        "effective_rank": eff_rank,
        "rank_90pct_energy": int(np.searchsorted(cum, 0.90) + 1),
        "rank_99pct_energy": int(np.searchsorted(cum, 0.99) + 1),
        "dim_var_median": float(np.median(dim_var)),
        "dim_var_min": float(dim_var.min()), "dim_var_max": float(dim_var.max()),
        "frac_dims_var_gt_1e-4": float((dim_var > 1e-4).mean()),
    }
    path = RESULTS_DIR / "tables" / "drift_between_player_v11.json"
    path.write_text(json.dumps(out, indent=1))
    log.info("saved %s", path)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
