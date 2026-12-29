"""决胜实验（网格任务，审稿 decisive experiment）：t2021 截断协议下三臂对比。

臂（同骨架/同截断语料/同预算，唯一差别 = 预训练目标）：
  v16dyn   重建 + 阻尼动力学（pretrain_v16_dyn_t2021）
  v16recon 仅遮蔽重建（pretrain_v16_recon_t2021）
  scratch  同架构随机初始化、仅下游监督（fig_grid_scratch 预测）
基线：hand（手工聚合 + ET）、elo（elo_ref 单特征 Ridge）。
协议与 fig_grid_ablation 相同：<=2021 训练、2023+ 测试、L=60 状态 + Ridge；
500 次球员级配对 bootstrap，同一次抽样评估全部模型。
输出 results/tables/fig_grid_v18main.json
"""
from __future__ import annotations

import itertools
import json
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, TABLES_DIR
from .fig_grid_history_horizon import BINS, build_samples

log = logging.getLogger("fig_grid_v16")
N_BOOT = 500
VARIANTS = {
    "v17first": "grid_states_pretrain_v18_dual_main_best",
    "v16recon": "grid_states_pretrain_v16_recon_t2021_best",
}


def load_states(samples: pd.DataFrame, tag: str) -> np.ndarray:
    X = np.load(PROCESSED_DIR / f"{tag}.npy", mmap_mode="r")
    meta = pd.read_parquet(PROCESSED_DIR / f"{tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    idx = {(p, int(k)): i for i, (p, k) in
           enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
    d = X.shape[1]
    S = np.zeros((len(samples), d), dtype=np.float32)
    for i, (p, k) in enumerate(zip(samples["player_id"], samples["ref_k"])):
        j = idx.get((p, int(k)))
        if j is not None:
            S[i] = np.asarray(X[j])
    return S


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(0)
    samples = build_samples()
    samples["player_id"] = samples["player_id"].astype(str)
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    log.info("samples=%d train=%d test=%d", len(samples), is_tr.sum(), is_te.sum())
    players_te = samples["player_id"].to_numpy()[is_te]
    upl = np.unique(players_te)

    feats = {}
    for name, tag in VARIANTS.items():
        try:
            feats[name] = load_states(samples, tag)
        except FileNotFoundError:
            log.warning("variant %s states not ready, skipped", name)
    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref", "elos_ref"]].to_numpy()
    F_elo = samples[["elo_ref"]].to_numpy()

    scratch = {}
    npz_path = TABLES_DIR / "fig_grid_scratch_preds.npz"
    if npz_path.exists():
        npz = np.load(npz_path, allow_pickle=True)
        for bi, (a, b) in enumerate(BINS):
            k = f"{a}-{b}"
            if f"pred_{k}" in npz:
                scratch[k] = (npz[f"pred_{k}"], npz[f"yte_{k}"], npz[f"player_{k}"])
    else:
        log.warning("scratch predictions not ready, skipped")

    out = {"n_train": int(is_tr.sum()), "n_test": int(is_te.sum()),
           "bins": [f"{a}-{b}" for a, b in BINS], "models": {}, "paired_delta": {}}
    for bi, (a, b) in enumerate(BINS):
        key = f"{a}-{b}"
        y = samples[f"y{bi}"].to_numpy()
        ytr, yte = y[is_tr], y[is_te]

        preds = {}
        for name, S in feats.items():
            clf = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            clf.fit(S[is_tr], ytr)
            preds[name] = clf.predict(S[is_te])
        et = ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=0,
                                 min_samples_leaf=5)
        et.fit(F_hand[is_tr], ytr)
        preds["hand"] = et.predict(F_hand[is_te])
        re_elo = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        re_elo.fit(F_elo[is_tr], ytr)
        preds["elo"] = re_elo.predict(F_elo[is_te])

        # scratch：预测基于同一 test 掩码，但样本顺序需对齐
        if key in scratch:
            p_sc, y_sc, pl_sc = scratch[key]
            assert np.all(pl_sc == players_te) or len(pl_sc) <= len(players_te)
            # 以 (player, 顺序) 对齐：scratch 的 te 掩码含 ok 过滤，逐个匹配
            # 简化：按球员分组均值对齐不安全，这里要求长度一致或做交集
            if len(pl_sc) == len(players_te) and np.all(pl_sc == players_te):
                preds["scratch"] = p_sc
            else:
                log.warning("bin %s scratch alignment mismatch, skipped", key)

        models = list(preds)
        boot = {m: [] for m in models}
        # M5-4 修正：按球员索引重采样并保留重复（np.isin 布尔掩码会丢弃
        # 重复抽样、把 CI 人为压窄；真正的 cluster bootstrap 要保留重复行）
        rows_by_p: dict[str, list[int]] = {}
        for i, p in enumerate(players_te):
            rows_by_p.setdefault(p, []).append(i)
        for _ in range(N_BOOT):
            samp = rng.choice(upl, size=len(upl), replace=True)
            idx = np.concatenate([rows_by_p[p] for p in samp])
            if len(idx) < 100 or np.std(yte[idx]) < 1e-6:
                continue
            for name in models:
                boot[name].append(r2_score(yte[idx], preds[name][idx]))
        row = {}
        for name in models:
            arr = np.array(boot[name])
            row[name] = {"r2": float(r2_score(yte, preds[name])),
                         "lo": float(np.percentile(arr, 2.5)),
                         "hi": float(np.percentile(arr, 97.5))}
            log.info("bin %s %-8s R2=%.3f [%.3f, %.3f]", key, name,
                     row[name]["r2"], row[name]["lo"], row[name]["hi"])
        out["models"][key] = row
        for pair in itertools.combinations(models, 2):
            d = np.array(boot[pair[0]]) - np.array(boot[pair[1]])
            out["paired_delta"].setdefault(f"{pair[0]}-{pair[1]}", {})[key] = {
                "mean": float(d.mean()),
                "lo": float(np.percentile(d, 2.5)),
                "hi": float(np.percentile(d, 97.5)),
                "p_pos": float((d > 0).mean())}
            log.info("  Δ %s-%s: %+.4f [%.4f, %.4f] P(>0)=%.2f",
                     pair[0], pair[1], d.mean(),
                     np.percentile(d, 2.5), np.percentile(d, 97.5), (d > 0).mean())

    with open(TABLES_DIR / "fig_grid_v18main.json", "w") as f:
        json.dump(out, f, indent=2)
    log.info("saved fig_grid_v18main.json")


if __name__ == "__main__":
    main()
