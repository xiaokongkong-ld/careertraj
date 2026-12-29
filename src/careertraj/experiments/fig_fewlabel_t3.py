"""少标签适配曲线（few-label adaptation）：T3 六个月胜率口径。

在相同输入、相同时间切分下，只改变下游训练标签预算（5%/10%/25%/100%，
球员级抽样，5 次重复），比较：
  ours  冻结 hoxp 三种子集成状态 + Ridge
  hand  手工聚合 + ExtraTrees
  elo   elo_ref 单特征 Ridge
回答基座模型的实际问题：使用者只有少量标注时，冻结表征能省多少数据。
输出 results/tables/fig_fewlabel_t3.json
"""
from __future__ import annotations

import json
import logging

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, TABLES_DIR
from .fig_grid_time6mo_v18main import build_samples_time
from .fig_grid_oneckpt import SEEDS, load_states

log = logging.getLogger("fig_fewlabel_t3")
FRACS = [0.05, 0.10, 0.25, 1.0]
N_REP = 5


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    samples = build_samples_time()
    samples["player_id"] = samples["player_id"].astype(str)
    year = samples["ref_date"].dt.year
    is_tr = (year <= 2021).to_numpy()
    is_te = (year >= 2023).to_numpy()
    players_te = samples["player_id"].to_numpy()[is_te]
    y = samples["y"].to_numpy()
    yte = y[is_te]
    log.info("train=%d test=%d", is_tr.sum(), is_te.sum())

    S_seeds = [load_states(samples, f"grid_states_pretrain_v18_dual_hoxp_{sd}_best")
               for sd in SEEDS]
    F_hand = samples[["wr20", "dom20", "oppo20", "elo_ref", "elos_ref"]].to_numpy()
    F_elo = samples[["elo_ref"]].to_numpy()

    tr_idx = np.where(is_tr)[0]
    tr_players = np.unique(samples["player_id"].to_numpy()[is_tr])
    rng = np.random.default_rng(0)

    out = {"fracs": FRACS, "n_rep": N_REP, "n_test": int(is_te.sum()),
           "targets": "6mo win rate", "results": {}}
    for frac in FRACS:
        runs = {"ours": [], "hand": [], "elo": []}
        for rep in range(N_REP):
            if frac >= 1.0:
                sub = tr_idx
            else:
                keep_p = set(rng.choice(tr_players,
                                        size=max(1, int(len(tr_players) * frac)),
                                        replace=False))
                sub = tr_idx[np.isin(samples["player_id"].to_numpy()[is_tr],
                                     list(keep_p))]
                sub = tr_idx[np.isin(samples["player_id"].to_numpy()[tr_idx - tr_idx[0]]
                                     if False else samples["player_id"].to_numpy()[is_tr],
                                     list(keep_p))]
            ysub = y[sub]
            # ours：三种子各训 Ridge，预测取平均；alpha 在子样本内做 90/10
            # 球员级内验证选取（低标签下高维岭回归需要更强正则），1.0 时固定 10
            alphas = [10.0] if frac >= 1.0 else [1.0, 10.0, 100.0, 1000.0]
            p_ours = np.zeros(is_te.sum())
            for S in S_seeds:
                best_a = alphas[0]
                if len(alphas) > 1:
                    sub_players = np.unique(samples["player_id"].to_numpy()[sub])
                    ivp = set(rng.choice(sub_players,
                                         size=max(1, int(len(sub_players) * 0.9)),
                                         replace=False))
                    iv_mask = np.isin(samples["player_id"].to_numpy()[sub], list(ivp))
                    s_tr, s_va = sub[iv_mask], sub[~iv_mask]
                    best_a, best_mse = alphas[0], np.inf
                    for a in alphas:
                        c0 = make_pipeline(StandardScaler(), Ridge(alpha=a))
                        c0.fit(S[s_tr], y[s_tr])
                        mse = float(np.mean((c0.predict(S[s_va]) - y[s_va]) ** 2))
                        if mse < best_mse:
                            best_a, best_mse = a, mse
                clf = make_pipeline(StandardScaler(), Ridge(alpha=best_a))
                clf.fit(S[sub], ysub)
                p_ours += clf.predict(S[is_te])
            runs["ours"].append(r2_score(yte, p_ours / len(S_seeds)))
            et = ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=rep,
                                     min_samples_leaf=5)
            et.fit(F_hand[sub], ysub)
            runs["hand"].append(r2_score(yte, et.predict(F_hand[is_te])))
            re_elo = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            re_elo.fit(F_elo[sub], ysub)
            runs["elo"].append(r2_score(yte, re_elo.predict(F_elo[is_te])))
        out["results"][str(frac)] = {
            m: {"r2_mean": float(np.mean(v)), "r2_sd": float(np.std(v)),
                "runs": [float(x) for x in v]} for m, v in runs.items()}
        log.info("frac=%.2f ours=%.3f±%.3f hand=%.3f±%.3f elo=%.3f±%.3f",
                 frac, np.mean(runs["ours"]), np.std(runs["ours"]),
                 np.mean(runs["hand"]), np.std(runs["hand"]),
                 np.mean(runs["elo"]), np.std(runs["elo"]))
    (TABLES_DIR / "fig_fewlabel_t3.json").write_text(json.dumps(out, indent=1))
    log.info("saved fig_fewlabel_t3.json")


if __name__ == "__main__":
    main()
