"""W3 验收评估（HANDOFF §5-3）：
1. val 重建 Smooth L1 < 0.35   —— 训练循环已报，见 results/tables/pretrain_metrics.json
2. embedding kNN 场地纯度 ≥ 0.7 —— 本脚本
3. 人工抽查 50 例近邻语义      —— 本脚本导出 results/tables/knn_samples.csv 供人工过目

用法：python -m careertraj.eval_acceptance [--ckpt results/checkpoints/pretrain_best.pt]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .clusters import load_clusters
from .dataset import SURFACE_VOCAB, TIER_VOCAB, WindowTokenDataset, collate, numeric_channels
from .model import CareerTrajModel
from .paths import RESULTS_DIR, STATE_WINDOWS_PARQUET
from .state_windows import feature_columns

log = logging.getLogger("eval")

TABLES_DIR = RESULTS_DIR / "tables"


@torch.no_grad()
def embed_windows(model, ds, device, batch_size=512) -> np.ndarray:
    model.eval()
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    embs = []
    for batch in dl:
        out = model(
            batch["numeric"].to(device),
            batch["surface"].to(device),
            batch["tier"].to(device),
        )
        embs.append(out["state"].cpu().numpy())
    return np.concatenate(embs)


def modal_surface_label(window_row: pd.Series) -> str:
    shares = {s: window_row.get(f"share__surface_{s}", 0.0) for s in ("Hard", "Clay", "Grass")}
    top, v = max(shares.items(), key=lambda kv: kv[1])
    return top if v >= 0.6 else "Mixed"  # 无主导场地的窗口不参与纯度统计


def knn_purity(emb: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    """留一法 kNN：邻居中与自身场地标签一致的比例（只在非 Mixed 窗口上统计）。"""
    keep = labels != "Mixed"
    X = emb[keep]
    y = labels[keep]
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-9)
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -np.inf)
    nn_idx = np.argpartition(-sim, k, axis=1)[:, :k]
    hits = (y[nn_idx] == y[:, None]).mean()
    return float(hits)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(RESULTS_DIR / "checkpoints" / "pretrain_best.pt"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--n_samples", type=int, default=50, help="导出供人工抽查的近邻对数")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tag = Path(args.ckpt).stem  # 按 checkpoint 名区分 v1/v2 输出
    accept_json = TABLES_DIR / f"acceptance_w3_{tag}.json"
    knn_csv = TABLES_DIR / f"knn_samples_{tag}.csv"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    model_kwargs = dict(
        n_numeric=len(numeric_channels()),
        n_surface=len(SURFACE_VOCAB),
        n_tier=len(TIER_VOCAB),
        d_model=cfg["model"]["d_model"],
        n_layers=cfg["model"]["n_layers"],
        n_heads=cfg["model"]["n_heads"],
        dim_ff=cfg["model"]["dim_ff"],
        dropout=cfg["model"]["dropout"],
        max_len=cfg["data"]["max_len"],
        proj_dim=cfg["model"]["proj_dim"],
    )
    if cfg["model"].get("arch", "v1") == "v2":
        from .model_v2 import CareerTrajModelV2

        model_kwargs["days_idx"] = numeric_channels().index("days_since_prev")
        model = CareerTrajModelV2(**model_kwargs).to(device)
    else:
        model = CareerTrajModel(**model_kwargs).to(device)
    model.load_state_dict(ckpt["model"])

    clusters = load_clusters()
    ds = WindowTokenDataset("val", cfg["data"]["window_size"], clusters)
    emb = embed_windows(model, ds, device)

    windows = pd.read_parquet(STATE_WINDOWS_PARQUET)
    val_ids = set(ds.windows["window_id"].astype(str))
    w = windows[windows["window_id"].astype(str).isin(val_ids)].reset_index(drop=True)
    assert len(w) == len(emb)
    labels = w.apply(modal_surface_label, axis=1).to_numpy()

    purity = knn_purity(emb, labels, k=args.k)
    log.info("kNN surface purity (k=%d): %.4f (acceptance >= 0.7)", args.k, purity)

    # 导出人工抽查样本：随机窗口 + 最近邻（选手名/日期/场地/胜负率）
    rng = np.random.default_rng(0)
    Xn = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-9)
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -np.inf)
    rows = []
    for i in rng.choice(len(w), size=min(args.n_samples, len(w)), replace=False):
        j = int(sim[i].argmax())
        for role, r in (("query", w.iloc[i]), ("neighbor", w.iloc[j])):
            rows.append({
                "pair": int(i), "role": role, "player": r["player_name"], "tour": r["tour"],
                "end_date": str(r["end_date"])[:10],
                "modal_surface": modal_surface_label(r),
                "mean_win": round(float(r["mean__won"]), 3),
                "mean_firstWon_pct": round(float(r["mean__firstWon_pct"]), 3),
                "mean_opp_elo": round(float(r["mean__opp_elo"]), 1),
            })
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(knn_csv, index=False)

    result = {
        "knn_surface_purity": {"value": purity, "k": args.k, "threshold": 0.7,
                               "pass": purity >= 0.7},
        "n_val_windows": len(w),
        "samples_csv": str(knn_csv),
    }
    accept_json.write_text(json.dumps(result, indent=1))
    log.info("saved -> %s ; 人工抽查样本 -> %s", accept_json, knn_csv)


if __name__ == "__main__":
    main()
