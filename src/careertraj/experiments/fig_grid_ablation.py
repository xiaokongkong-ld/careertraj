"""决胜实验评测：时间截断预训练（<=2021）三变体在未来胜率网格任务上的对比。

变体（同骨架/语料/预算，唯一差别 = 预训练目标）：
  cond  跨度条件化 JEPA + 重建（pretrain_v13_cond_t2021）
  blind 随机跨度盲预测 + 重建（pretrain_v13_blind_t2021）
  recon 仅遮蔽重建（pretrain_v13_recon_t2021）
协议：与 fig_grid_history_horizon 相同的样本/切分（<=2021 训练、2023+ 测试），
  L=60 回望状态 + Ridge；hand+ET 基线。500 次球员级配对 bootstrap：
  同一次抽样评估全部模型，报告 R2 及成对差（cond-blind / cond-recon /
  blind-recon / cond-hand）的 95% 区间。
输出 results/tables/fig_grid_ablation_t2021.json
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from careertraj.paths import PROCESSED_DIR, TABLES_DIR  # noqa: E402
from careertraj.experiments.fig_grid_history_horizon import BINS, build_samples  # noqa: E402

log = logging.getLogger("fig_grid_ablation")
N_BOOT = 500
VARIANTS = {
    "cond": "grid_states_pretrain_v13_cond_t2021_best",
    "blind": "grid_states_pretrain_v13_blind_t2021_best",
    "recon": "grid_states_pretrain_v13_recon_t2021_best",
    "dyn": "grid_states_pretrain_v14_dyn_t2021_best",
    "dyn2": "grid_states_pretrain_v14_dyn2_t2021_best",
    "v15": "grid_states_pretrain_v15_dyn_full_best",
}


def load_states(samples: pd.DataFrame, tag: str) -> np.ndarray:
    X = np.load(PROCESSED_DIR / f"{tag}.npy", mmap_mode="r")
    meta = pd.read_parquet(PROCESSED_DIR / f"{tag}_meta.parquet")
    meta["player_id"] = meta["player_id"].astype(str)
    idx = {(p, int(k)): i for i, (p, k) in
           enumerate(zip(meta["player_id"], meta["end_career_match_no"]))}
    d = X.shape[1]
    S = np.zeros((len(samples), d), dtype=np.float32)
    missing = 0
    for i, (p, k) in enumerate(zip(samples["player_id"], samples["ref_k"])):
        j = idx.get((p, int(k)))
        if j is None:
            missing += 1
            continue
        S[i] = np.asarray(X[j])
    if missing:
        log.warning("%s: %d/%d samples missing state", tag, missing, len(samples))
    return S


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(0)
    samples = build_samples()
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
            log.warning("variant %s embedding not ready, skipped", name)
    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref", "elos_ref"]].to_numpy()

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

        models = list(preds)
        # 配对 bootstrap：同一批球员抽样上同时评估全部模型
        boot = {m: [] for m in models}
        for _ in range(N_BOOT):
            samp = rng.choice(upl, size=len(upl), replace=True)
            m = np.isin(players_te, samp)
            if m.sum() < 100 or np.std(yte[m]) < 1e-6:
                continue
            for name in models:
                boot[name].append(r2_score(yte[m], preds[name][m]))
        row = {}
        for name in models:
            arr = np.array(boot[name])
            row[name] = {"r2": float(r2_score(yte, preds[name])),
                         "lo": float(np.percentile(arr, 2.5)),
                         "hi": float(np.percentile(arr, 97.5))}
            log.info("bin %s %-5s R2=%.3f [%.3f, %.3f]", key, name,
                     row[name]["r2"], row[name]["lo"], row[name]["hi"])
        out["models"][key] = row
        import itertools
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

    (TABLES_DIR / "fig_grid_ablation_t2021.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig_grid_ablation_t2021.json")


if __name__ == "__main__":
    main()
