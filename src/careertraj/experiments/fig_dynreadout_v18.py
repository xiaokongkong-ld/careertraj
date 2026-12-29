"""动力学读出头证据实验：预测的未来状态 ŝ 是否比当前状态 s_t 更有用？

真实任务口径（审稿人证据二）：在 T3 的非重叠远期窗口上，用主模型
（pretrain_v18_dual_hoxp_s42）的双时钟动力学头把当前状态外推到窗口中点：

    ŝ = s_t，其中动态子空间（后 128 维）替换为
        s_dyn + (Δm/60)·v_m(s_dyn) + (Δd/180)·v_d(s_dyn)

Δm = 窗口中点场数；Δd 由该球员截至 ref_k 的自身历史日程速率推算
（只用过去信息，无泄漏）。ŝ 与 s_t 分别过同款 Ridge（alpha=10）读出，
在 2023+ 测试集上比 R²，球员级配对 bootstrap 500 次。

覆盖网格分档（1-5/6-10/11-20/21-40 场）与 6 个月口径。
输出 results/tables/fig_dynreadout_v18.json
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, RESULTS_DIR, TABLES_DIR
from .fig_grid_history_horizon import BINS, PLAYER_MATCHES_PARQUET, build_samples
from .fig_grid_time6mo_v18main import build_samples_time
from .. import pretrain_v15, pretrain_v18  # noqa: F401  (monkeypatch 生效)

log = logging.getLogger("fig_dynreadout_v18")
CKPT = "pretrain_v18_dual_hoxp_s42_best"
GRID_TAG = f"grid_states_{CKPT}"
DYN_DIM = 128
N_BOOT = 500


def load_predictor(device: str):
    ck = torch.load(RESULTS_DIR / "checkpoints" / f"{CKPT}.pt",
                    map_location=device, weights_only=False)
    pred = pretrain_v18.DualClockPredictor(DYN_DIM).to(device)
    pred.load_state_dict(ck["predictor"])
    pred.eval()
    return pred


def load_states(samples: pd.DataFrame) -> np.ndarray:
    X = np.load(PROCESSED_DIR / f"{GRID_TAG}.npy", mmap_mode="r")
    meta = pd.read_parquet(PROCESSED_DIR / f"{GRID_TAG}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    idx = {(p, int(k)): i for i, (p, k) in
           enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
    S = np.zeros((len(samples), X.shape[1]), dtype=np.float32)
    for i, (p, k) in enumerate(zip(samples["player_id"], samples["ref_k"])):
        j = idx.get((p, int(k)))
        if j is not None:
            S[i] = np.asarray(X[j])
    return S


def add_pace(samples: pd.DataFrame) -> pd.DataFrame:
    """每名球员截至 ref_k 的历史日程速率：days_per_match（仅用过去信息）。"""
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET,
                         columns=["player_id", "career_match_no", "date"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm["date"] = pd.to_datetime(pm["date"])
    first = (pm.sort_values("career_match_no").groupby("player_id")
             .first().reset_index()[["player_id", "date"]]
             .rename(columns={"date": "debut"}))
    samples = samples.merge(first, on="player_id", how="left")
    elapsed = (samples["ref_date"] - samples["debut"]).dt.days.clip(lower=1)
    samples["days_per_match"] = elapsed / (samples["ref_k"] - 1).clip(lower=1)
    return samples


def rollout(S: np.ndarray, dm: np.ndarray, dd: np.ndarray,
            predictor, device: str) -> np.ndarray:
    """ŝ：静态前 384 维不变，动态子空间过一阶双时钟展开。"""
    out = S.copy()
    with torch.no_grad():
        s_dyn = torch.from_numpy(S[:, -DYN_DIM:]).to(device)
        deltas = torch.from_numpy(
            np.stack([dm, dd], axis=1)).float().to(device)
        out[:, -DYN_DIM:] = predictor(s_dyn, deltas).cpu().numpy()
    return out


def compare(S_now, S_hat, is_tr, is_te, y, players_te, rng):
    ytr, yte = y[is_tr], y[is_te]
    preds = {}
    for name, S in (("now", S_now), ("hat", S_hat)):
        clf = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        clf.fit(S[is_tr], ytr)
        preds[name] = clf.predict(S[is_te])
    upl = np.unique(players_te)
    boot = {m: [] for m in preds}
    for _ in range(N_BOOT):
        samp = rng.choice(upl, size=len(upl), replace=True)
        m = np.isin(players_te, samp)
        if m.sum() < 100 or np.std(yte[m]) < 1e-6:
            continue
        for name in preds:
            boot[name].append(r2_score(yte[m], preds[name][m]))
    res = {}
    for name in preds:
        arr = np.array(boot[name])
        res[name] = {"r2": float(r2_score(yte, preds[name])),
                     "lo": float(np.percentile(arr, 2.5)),
                     "hi": float(np.percentile(arr, 97.5))}
    d = np.array(boot["hat"]) - np.array(boot["now"])
    res["delta"] = {"mean": float(d.mean()),
                    "lo": float(np.percentile(d, 2.5)),
                    "hi": float(np.percentile(d, 97.5)),
                    "p_pos": float((d > 0).mean())}
    return res


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = load_predictor(device)
    out = {"ckpt": CKPT, "tasks": {}}

    # --- 网格分档：Δm = 档中点，Δd = Δm × 自身历史 days/match ---
    samples = add_pace(build_samples())
    samples["player_id"] = samples["player_id"].astype(str)
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    players_te = samples["player_id"].to_numpy()[is_te]
    S_now = load_states(samples)
    dpm = samples["days_per_match"].to_numpy(dtype=np.float32)
    for bi, (a, b) in enumerate(BINS):
        mid = (a + b) / 2.0
        dm = np.full(len(samples), mid, dtype=np.float32)
        dd = dm * dpm
        S_hat = rollout(S_now, dm, dd, predictor, device)
        y = samples[f"y{bi}"].to_numpy()
        res = compare(S_now, S_hat, is_tr, is_te, y, players_te, rng)
        out["tasks"][f"bin_{a}_{b}"] = res
        log.info("[bin %d-%d] s_t=%.3f ŝ=%.3f Δ=%+.4f P(>0)=%.2f",
                 a, b, res["now"]["r2"], res["hat"]["r2"],
                 res["delta"]["mean"], res["delta"]["p_pos"])

    # --- 6 个月口径：Δd = 91.5（窗口中点），Δm = 91.5 / days_per_match ---
    samples6 = add_pace(build_samples_time())
    samples6["player_id"] = samples6["player_id"].astype(str)
    year = samples6["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    players_te = samples6["player_id"].to_numpy()[is_te]
    S_now = load_states(samples6)
    dpm = samples6["days_per_match"].to_numpy(dtype=np.float32)
    dd = np.full(len(samples6), 91.5, dtype=np.float32)
    dm = dd / np.maximum(dpm, 1.0)
    S_hat = rollout(S_now, dm, dd, predictor, device)
    y = samples6["y"].to_numpy()
    res = compare(S_now, S_hat, is_tr, is_te, y, players_te, rng)
    out["tasks"]["six_month"] = res
    log.info("[6mo] s_t=%.3f ŝ=%.3f Δ=%+.4f P(>0)=%.2f",
             res["now"]["r2"], res["hat"]["r2"],
             res["delta"]["mean"], res["delta"]["p_pos"])

    (TABLES_DIR / "fig_dynreadout_v18.json").write_text(
        json.dumps(out, indent=1))
    log.info("saved fig_dynreadout_v18.json")


if __name__ == "__main__":
    main()
