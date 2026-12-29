"""审稿补实验 1a：T1 仅预训练未见球员 + 对手视角泄漏量化。

（i）将 A 队列限制为预训练 val+test 划分的球员（他们的比赛从未以窗口主身份
    进入预训练），同协议（3x5 球员级分层 CV，pooled OOF）重跑 T1。
（ii）泄漏量化：这些球员生涯前 50 场中，有多少比例的对手属于预训练 train 划分
    ——即该场比赛以对手视角出现在预训练窗口里。注意 token 只携带窗口主本人的
    技术统计与"对手强度"数值通道（opp_elo/opp_rank），不含未见球员本人的
    发球/接发统计，也不含对手身份嵌入（模型输入仅有数值/场地/级别三类）。

用法：python -m careertraj.experiments.fig6_t1_unseen --emb-tag pretrain_v11_best_2005_v2
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PLAYER_MATCHES_PARQUET, PROCESSED_DIR, RESULTS_DIR
from .fig6_t1 import build_features, build_handcrafted, build_labels
from .fig6_t1_finetune import PlayerWindowDataset
from .fig6_t1_topn import pd_read

log = logging.getLogger("fig6_t1_unseen")
THRESHOLDS = (5, 10, 20, 50)


def exposure_report(unseen: list[str], train_ids: set[str]) -> dict:
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET,
                         columns=["player_id", "career_match_no", "opp_id"])
    pm["player_id"] = pm["player_id"].astype(str)
    pm["opp_id"] = pm["opp_id"].astype(str)
    pm = pm[(pm["player_id"].isin(unseen)) & (pm["career_match_no"] <= 50)]
    frac_per_player = pm.assign(hit=pm["opp_id"].isin(train_ids)).groupby(
        "player_id")["hit"].mean()
    return {"n_unseen": len(unseen),
            "mean_frac_matches_vs_train_split": float(frac_per_player.mean()),
            "median_frac": float(frac_per_player.median()),
            "max_frac": float(frac_per_player.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-tag", default="pretrain_v11_best_2005_v2")
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tag", default="v11_unseen")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    splits = json.loads((PROCESSED_DIR / "splits_v2.json").read_text())["players"]
    unseen_ids = set(splits["val"]) | set(splits["test"])
    train_ids = set(splits["train"])

    data = PlayerWindowDataset(60, window_end=None, max_windows=7,
                               windows_name=args.windows_name)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    unseen = [p for p in players if p in unseen_ids]
    log.info("cohort A: %d | pretrain-unseen (val+test): %d", len(players), len(unseen))

    exp = exposure_report(unseen, train_ids)
    log.info("leakage exposure: %s", exp)

    lab = lab.loc[unseen]
    X = np.load(PROCESSED_DIR / f"embeddings_{args.emb_tag}.npy", mmap_mode="r")
    meta = pd_read(args.emb_tag)
    emb = build_features(meta, np.asarray(X), pool="mean")
    emb.index = emb.index.astype(str)
    hand = build_handcrafted(args.windows_name)
    hand.index = hand.index.astype(str)
    elo_cols = [c for c in lab.columns if c.startswith("elo_")]
    elo = lab[elo_cols]

    common = [p for p in unseen if p in emb.index and p in hand.index]
    log.info("eval cohort: %d", len(common))
    Xs = {
        "embed_v11": np.nan_to_num(emb.loc[common].to_numpy(dtype="float64"), nan=0.0),
        "hand": np.nan_to_num(hand.loc[common].to_numpy(dtype="float64"), nan=0.0),
        "elo": np.nan_to_num(elo.loc[common].to_numpy(dtype="float64"), nan=0.0),
    }

    results = {"n_players_unseen": len(common), "emb_tag": args.emb_tag,
               "exposure": exp, "thresholds": {}}
    for T in THRESHOLDS:
        y = (lab.loc[common, "best_rank"].to_numpy() <= T).astype(int)
        pos = int(y.sum())
        res_t = {"n_pos": pos, "prevalence": pos / len(common), "models": {}}
        for mname, Xm in Xs.items():
            oof = np.zeros(len(common)); cnt = np.zeros(len(common), dtype=int)
            rng = np.random.default_rng(42)
            for r in range(args.repeats):
                skf = StratifiedKFold(5, shuffle=True,
                                      random_state=int(rng.integers(0, 2**31 - 1)))
                for tr, te in skf.split(Xm, y):
                    if mname == "elo":
                        m = make_pipeline(StandardScaler(),
                                          LogisticRegression(max_iter=2000))
                    else:
                        m = ExtraTreesClassifier(
                            n_estimators=500, min_samples_leaf=5, n_jobs=-1,
                            random_state=int(rng.integers(0, 2**31 - 1)))
                    m.fit(Xm[tr], y[tr])
                    oof[te] += m.predict_proba(Xm[te])[:, 1]; cnt[te] += 1
            p = oof / cnt
            auc = float(roc_auc_score(y, p))
            res_t["models"][mname] = {"auc": auc}
            log.info("== top%-4d %-9s AUC %.4f (pos %d) ==", T, mname, auc, pos)
        results["thresholds"][f"top{T}"] = res_t

    out = RESULTS_DIR / "tables" / f"fig6_t1_topn_{args.tag}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    log.info("saved %s", out)
    print(json.dumps({"n": len(common), "exposure": exp}, indent=1))
    for T in THRESHOLDS:
        r = results["thresholds"][f"top{T}"]
        print(f"top{T:>3} (pos {r['n_pos']:>4}): " +
              " | ".join(f"{m} {v['auc']:.4f}" for m, v in r["models"].items()))


if __name__ == "__main__":
    main()
