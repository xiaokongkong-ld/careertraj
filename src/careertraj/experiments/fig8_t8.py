"""Fig 8 / T8：未来状态预测——用最近 L 场预测未来 H 个月总胜率。

样本：(选手, 参照点)，参照点取每个满窗结束处（20/25/30...场）。
标签：参照日之后 H 个月内（3/6/12）的胜率（样本<10 场则丢弃）。
特征：基座 state（最近 1/2/3 窗口均值，L≈20/40/60 场）；基线：近 20 场胜率、Elo。
切分：参照日 <=2021 训练 / 2022 val / 2023+ 测试。指标 R²、MAE、Pearson r。
输出 lookback × horizon 的 predictability surface。

用法：
  python -m careertraj.experiments.fig8_t8
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PLAYER_MATCHES_PARQUET, PROCESSED_DIR, TABLES_DIR
from .fig7_t5 import load_embeddings, states_for

log = logging.getLogger("fig8_t8")
HORIZONS = [1, 3, 6, 12]   # 月
LOOKBACKS = [1, 2, 3, 4, 6]  # 窗口数（≈20/40/60/80/120 场）


def build_samples() -> pd.DataFrame:
    """(player, ref_k, ref_date) -> 各 H 的未来胜率。"""
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=[
        "player_id", "career_match_no", "date", "won", "elo"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm["date"] = pd.to_datetime(pm["date"])
    pm = pm.sort_values(["player_id", "career_match_no"])

    rows = []
    for pid, g in pm.groupby("player_id"):
        ks = g["career_match_no"].to_numpy()
        ds = g["date"].to_numpy()
        ws = g["won"].to_numpy(dtype=float)
        es = g["elo"].to_numpy()
        # 参照点：第 40, 60, 80, ... 场（至少 2 个窗口历史，隔 20 场一个点）
        for rk in range(40, int(ks.max()), 20):
            j = np.searchsorted(ks, rk)  # 第 rk 场的位置（参照日=该场日期）
            if j >= len(ks):
                continue
            ref_date = ds[j]
            row = {"player_id": pid, "ref_k": rk, "ref_date": ref_date,
                   "elo_ref": es[j - 1] if j > 0 else 1500.0}
            fut = ds > ref_date
            for H in HORIZONS:
                m = fut & (ds <= ref_date + np.timedelta64(H * 30, "D"))
                row[f"y{H}"] = ws[m].mean() if m.sum() >= 10 else np.nan
            # 基线：近 20 场胜率
            s = max(0, j - 20)
            row["wr20_ref"] = ws[s:j].mean() if j - s >= 10 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    samples = build_samples()
    log.info("samples: %d (players=%d)", len(samples), samples.player_id.nunique())
    import os
    _tag = os.environ.get("CAREERTRAJ_FIG7_TAG", "")
    samples.to_parquet(PROCESSED_DIR / f"fig8_t8_samples{_tag}.parquet")

    X, by_player = load_embeddings()
    d = X.shape[1]
    states = {L: np.zeros((len(samples), d), dtype=np.float32) for L in LOOKBACKS}
    ok = np.zeros(len(samples), bool)
    for i, r in enumerate(samples.itertuples()):
        for L in LOOKBACKS:
            s = states_for(by_player, X, r.player_id, int(r.ref_k) + 1, L)
            if s is None:
                break
            states[L][i] = s
        else:
            ok[i] = True
    log.info("coverage %.3f", ok.mean())

    year = samples["ref_date"].dt.year
    is_tr = ((year <= 2021) & ok).to_numpy()
    is_te = ((year >= 2023) & ok).to_numpy()

    out = {"n_samples": int(len(samples)), "horizons_months": HORIZONS,
           "surface": {}}
    for H in HORIZONS:
        y = samples[f"y{H}"].to_numpy()
        valid = ~np.isnan(y)
        tr, te = is_tr & valid, is_te & valid
        yt = y[te]
        row = {"n_test": int(te.sum())}
        # 基线：近 20 场胜率 / Elo
        for name, F in [("wr20", samples[["wr20_ref"]].to_numpy()),
                        ("elo", samples[["elo_ref"]].to_numpy())]:
            clf = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            clf.fit(np.nan_to_num(F[tr]), y[tr])
            p = clf.predict(np.nan_to_num(F[te]))
            row[name] = {"r2": float(r2_score(yt, p)),
                         "mae": float(mean_absolute_error(yt, p))}
        # ours：state（lookback 扫描）
        for L in LOOKBACKS:
            F = states[L]
            clf = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            clf.fit(F[tr], y[tr])
            p = clf.predict(F[te])
            row[f"state_L{L}"] = {"r2": float(r2_score(yt, p)),
                                  "mae": float(mean_absolute_error(yt, p))}
        out["surface"][f"H{H}"] = row
        log.info("H=%dm: %s", H, row)

    (TABLES_DIR / "fig8_t8.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["surface"], indent=1))


if __name__ == "__main__":
    main()
