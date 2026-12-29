"""球探模式：用论文主配置（v2 last2 微调 + 增强）在全量 362 人上训练，
对指定在役选手做样本外 Top-20 / Top-10 概率预测；同口径 ExtraTrees 手工基线对照。

用法：
  python -m careertraj.experiments.predict_player --players 223253 221012 --seeds 5
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesClassifier

from ..embed import build_model
from ..paths import RESULTS_DIR
from .fig6_t1 import build_handcrafted, build_labels
from .fig6_t1_finetune import (PlayerWindowDataset, TemporalHead,
                               predict_probs, train_one_fold)

log = logging.getLogger("predict_player")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v2_best.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--targets", nargs="+", default=["top20", "top10"],
                    help="top20 / top10 / top5（top5 由 best_rank<=5 现算）")
    ap.add_argument("--window-end", type=int, default=None,
                    help="只用 end_career_match_no<=该值的窗口（如 100=前100场）；缺省前7窗≈前50场")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    data = PlayerWindowDataset(ckpt["cfg"]["data"]["window_size"],
                               window_end=args.window_end)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    lab["top5"] = (lab["best_rank"] <= 5).astype(int)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    train_players = [p for p in cohort if p in data.player_windows]
    lab_tr = lab.loc[train_players]
    log.info("train cohort: %d players", len(train_players))

    targets = [p for p in args.players if p in data.player_windows]
    missing = [p for p in args.players if p not in data.player_windows]
    for m in missing:
        log.warning("player %s has <3 state windows, skipped", m)
    if not targets:
        return
    from ..paths import PLAYER_MATCHES_PARQUET
    pm_names = pd.read_parquet(PLAYER_MATCHES_PARQUET,
                               columns=["player_id", "player_name"])
    name_map = (pm_names.drop_duplicates("player_id")
                .set_index(pm_names.drop_duplicates("player_id")["player_id"].astype(str))
                ["player_name"])

    if args.window_end:
        from ..paths import STATE_WINDOWS_PARQUET
        from .fig6_t1 import feature_columns
        win = pd.read_parquet(STATE_WINDOWS_PARQUET.with_name("state_windows_2005.parquet"))
        win["player_id"] = win["player_id"].astype(str)
        feats = feature_columns(win)
        hand = (win[win["end_career_match_no"] <= args.window_end]
                .groupby("player_id")[feats].mean())
    else:
        hand = build_handcrafted()
    hand.index = hand.index.astype(str)

    for target in args.targets:
        y = lab_tr[target].to_numpy()
        # ---- CareerTraj 主配置：v2 + last2 + aug，多 seed 平均 ----
        preds = np.zeros(len(targets))
        for s in range(args.seeds):
            model = build_model(ckpt, device)
            head = TemporalHead(d_model=ckpt["cfg"]["model"]["d_model"]).to(device)
            model, head, auc_va = train_one_fold(
                model, head, data, train_players, y, device,
                mode="last2", augment=True, seed=1000 + s)
            p = predict_probs(model, head, data, targets,
                              np.zeros(len(targets)), device)
            preds += p
            log.info("%s seed%d | inner-val AUC %.4f", target, s, auc_va)
        preds /= args.seeds
        # ---- ExtraTrees 手工基线（全量训练） ----
        common = [p for p in train_players if p in hand.index]
        et = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=5,
                                  n_jobs=-1, random_state=42)
        et.fit(hand.loc[common].to_numpy(), lab.loc[common, target].to_numpy())
        p_et = et.predict_proba(hand.loc[targets].to_numpy())[:, 1]

        print(f"\n== {target} ==")
        for i, pid in enumerate(targets):
            print(f"{name_map.get(pid, pid):<22} P({target})  "
                  f"CareerTraj={preds[i]:.3f}   ExtraTrees手工={p_et[i]:.3f}")


if __name__ == "__main__":
    main()
