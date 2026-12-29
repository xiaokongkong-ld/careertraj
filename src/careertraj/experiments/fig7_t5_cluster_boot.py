"""T2 聚类 bootstrap：测试场比赛按球员聚类重抽样，给出 AUC 差的 CI 与 P(Δ>0)。

模型预测来源：
- ours_dyn / ours_recon：fig7_t5_finetune_v16.py --dump-preds 转储的 npz；
- elo：matches 的 elo_diff（单调分数，AUC 等价于 LR）；
- form_et：手工近期形态 + ExtraTrees（与 fig7_t5 同配方，现场重训）。

聚类单元 = 球员；抽样球员后取其参与的全部测试场比赛（A 或 B 在簇内）。
回应"68,481 场不能视为独立样本"的审稿意见。

用法：python -m careertraj.experiments.fig7_t5_cluster_boot
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

from ..paths import PROCESSED_DIR, TABLES_DIR
from .fig7_t5 import H2H_COLS

log = logging.getLogger("fig7_t5_cluster_boot")
B = 500
SEED = 0


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(SEED)
    d_dyn = np.load(PROCESSED_DIR / "fig7_t5_finetune_v16_preds.npz", allow_pickle=True)
    d_rec = np.load(PROCESSED_DIR / "fig7_t5_finetune_v16recon_preds.npz", allow_pickle=True)
    y = d_dyn["y"].astype(int)
    assert (y == d_rec["y"].astype(int)).all()
    A, B_ = d_dyn["A"], d_dyn["B"]
    elo = d_dyn["elo_diff"].astype(float)

    # 手工 ET 基线：与 fig7_t5 同配方（form + h2h），需在同一测试掩码上重训
    matches = pd.read_parquet(PROCESSED_DIR / "fig7_t5_matches_v2.parquet")
    z = np.load(PROCESSED_DIR / "fig7_t5_cache_v2.npz", allow_pickle=True)
    form = pd.DataFrame(z["form"], columns=z["form_cols"].tolist())
    h2h = pd.DataFrame(z["h2h"], columns=H2H_COLS)
    F_form = np.hstack([form.fillna(form.median(numeric_only=True)).fillna(0).to_numpy(),
                        h2h.fillna(0).to_numpy()])
    ok_v9 = np.load(PROCESSED_DIR / "fig7_t5_states_pretrain_v9_best.npz")["ok"]
    # 与 finetune 相同的测试掩码：ok_v9 & has(双边50场窗口) & 2023+
    # has 掩码从 preds 长度反推不可行，重新计算 coverage：
    win = pd.read_parquet(PROCESSED_DIR /
                          "fig7_t5_shortlook_windows_pretrain_v11_best_n50.parquet")
    ends_by_p = {str(p): g.sort_values("end_career_match_no")[
        "end_career_match_no"].to_numpy() for p, g in win.groupby("player_id")}
    year = matches["date"].dt.year.to_numpy()
    has = np.zeros(len(matches), bool)
    Am, Bm = matches["A"].to_numpy(), matches["B"].to_numpy()
    kA, kB = matches["kA"].to_numpy(), matches["kB"].to_numpy()
    for i in range(len(matches)):
        okA = okB = False
        e = ends_by_p.get(str(Am[i]))
        if e is not None and not np.isnan(kA[i]):
            okA = e[0] <= int(kA[i]) - 1
        e = ends_by_p.get(str(Bm[i]))
        if e is not None and not np.isnan(kB[i]):
            okB = e[0] <= int(kB[i]) - 1
        has[i] = okA and okB
    mask = ok_v9 & has
    is_tr = mask & (year <= 2021)
    is_te = mask & (year >= 2023)
    assert is_te.sum() == len(y), (is_te.sum(), len(y))
    yfull = matches["A_won"].to_numpy().astype(int)
    et = ExtraTreesClassifier(500, min_samples_leaf=20, n_jobs=-1,
                              random_state=0).fit(F_form[is_tr], yfull[is_tr])
    p_et = et.predict_proba(F_form[is_te])[:, 1]

    scores = {"ours_dyn": d_dyn["p"], "ours_recon": d_rec["p"],
              "form_et": p_et, "elo": elo}
    aucs = {k: roc_auc_score(y, v) for k, v in scores.items()}
    log.info("point AUCs: %s", {k: round(v, 4) for k, v in aucs.items()})

    # 球员簇 -> 比赛索引
    players = np.unique(np.concatenate([A, B_]))
    matches_of = {p: np.where((A == p) | (B_ == p))[0] for p in players}
    players = np.array([p for p in players if len(matches_of[p]) > 0])

    def boot_idx():
        take = rng.choice(players, len(players), replace=True)
        idx = np.concatenate([matches_of[p] for p in take])
        return idx

    pairs = [("ours_dyn", "form_et"), ("ours_dyn", "elo"),
             ("ours_dyn", "ours_recon")]
    out = {"n_test": int(len(y)), "aucs": aucs, "pairs": {}}
    for m1, m2 in pairs:
        diffs = []
        for _ in range(B):
            idx = boot_idx()
            if len(np.unique(y[idx])) < 2:
                continue
            diffs.append(roc_auc_score(y[idx], scores[m1][idx])
                         - roc_auc_score(y[idx], scores[m2][idx]))
        diffs = np.array(diffs)
        out["pairs"][f"{m1}-{m2}"] = {
            "mean": float(diffs.mean()),
            "lo": float(np.quantile(diffs, 0.025)),
            "hi": float(np.quantile(diffs, 0.975)),
            "p_pos": float((diffs > 0).mean()),
        }
        log.info("%s vs %s: Δ=%.4f [%.4f, %.4f] P=%.3f", m1, m2,
                 diffs.mean(), *np.quantile(diffs, [0.025, 0.975]),
                 (diffs > 0).mean())
    (TABLES_DIR / "fig7_t5_cluster_boot.json").write_text(
        json.dumps(out, indent=1))
    log.info("saved fig7_t5_cluster_boot.json")


if __name__ == "__main__":
    main()
