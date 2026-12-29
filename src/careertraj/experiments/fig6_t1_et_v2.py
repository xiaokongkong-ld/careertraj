"""T1 手工 ExtraTrees 基线（v2 数据 / 新队列版）。

与 fig6_t1_finetune 完全同协议：同队列（2005-2016 职业出道、>=60 场、>=3 窗口）、
同 3x5 分层 CV、同 pooled OOF hard AUC。特征 = 前 7 窗口的 82 维手工 signature 均值。

运行（v7 环境）：
  CAREERTRAJ_PLAYER_MATCHES=...v2.parquet CAREERTRAJ_SPLITS=...splits_v2.json \
  CAREERTRAJ_STATE_WINDOWS=...state_windows_v2.parquet \
  python -m careertraj.experiments.fig6_t1_et_v2
"""
from __future__ import annotations

import json
import logging

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..paths import RESULTS_DIR
from .fig6_t1 import build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset

log = logging.getLogger(__name__)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--window-end", type=int, default=None,
                    help="生涯截点（如 50/100/150/200）；None=前 7 窗口（前 50 场）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    # 与 finetune 相同的选手过滤（PlayerWindowDataset 的窗口规则）
    data = PlayerWindowDataset(60, window_end=args.window_end,
                               max_windows=7 if args.window_end is None else 99,
                               windows_name=args.windows_name)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]
    log.info("cohort players: %d", len(players))

    hand = build_handcrafted(args.windows_name)
    if args.window_end is not None:
        from ..paths import STATE_WINDOWS_PARQUET
        from ..state_windows import feature_columns
        import pandas as pd
        win = pd.read_parquet(STATE_WINDOWS_PARQUET.with_name(args.windows_name))
        feats = feature_columns(win)
        win = win[win["end_career_match_no"] <= args.window_end]
        hand = win.sort_values(["player_id", "end_career_match_no"]).groupby("player_id")[feats].mean()
    hand.index = hand.index.astype(str)
    common = [p for p in players if p in hand.index]
    log.info("with handcrafted: %d", len(common))
    X = hand.loc[common].to_numpy(dtype="float64")
    X = np.nan_to_num(X, nan=0.0)

    results = {"n_players": len(common), "targets": {}}
    for target in ("top20", "top10"):
        y = lab.loc[common, target].to_numpy()
        oof = np.zeros(len(common)); cnt = np.zeros(len(common), dtype=int)
        rng = np.random.default_rng(42)
        for r in range(3):
            skf = StratifiedKFold(5, shuffle=True,
                                  random_state=int(rng.integers(0, 2**31 - 1)))
            for tr, te in skf.split(X, y):
                et = ExtraTreesClassifier(
                    n_estimators=500, min_samples_leaf=5, n_jobs=-1,
                    random_state=int(rng.integers(0, 2**31 - 1)))
                et.fit(X[tr], y[tr])
                oof[te] += et.predict_proba(X[te])[:, 1]; cnt[te] += 1
        p = oof / cnt
        auc = float(roc_auc_score(y, p))
        results["targets"][target] = {"auc": auc}
        log.info("== %s hand_extratrees pooled OOF AUC %.4f ==", target, auc)
        np.save(RESULTS_DIR / "tables" / f"fig6_t1_et_{args.tag}_oof_{target}.npy", p)

    out = RESULTS_DIR / "tables" / f"fig6_t1_et_{args.tag}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
