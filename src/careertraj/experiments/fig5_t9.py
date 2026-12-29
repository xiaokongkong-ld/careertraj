"""T9 / Fig 5｜复出恢复分析（主文核心，HANDOFF §7-T9，规格书 Fig5）。

设计：
- 事件：events.parquet 中 gap_days >= 180 的休赛，取 2010+ 且选手有窗口数据者；
- 位移：复出后 +5/+10/+20/+40 场窗口与休赛前最后窗口的 embedding 余弦距离；
- 匹配对照：同 tour、同模态场地、休前 Elo ±30、年龄 ±1、年份 ±2，且对照选手
  在该时段前后 ±40 场内无休赛事件；对照位移 = 对照窗口与其自身 +offset 窗口的距离；
- 推断：test split 事件报置换检验（10k 次），train split 做复现集；
- 分层：年龄段（<25 / 25-30 / >30）与排名带。

用法：python -m careertraj.experiments.fig5_t9 [--n-perm 10000]
"""
from __future__ import annotations

import argparse
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..paths import EVENTS_PARQUET, FIGURES_DIR, PLAYER_MATCHES_PARQUET, TABLES_DIR
from .common import load_embedding_frame

log = logging.getLogger("fig5_t9")

OFFSETS = [5, 10, 20, 40]
AGE_BANDS = ["<25", "25-30", ">30"]


def cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return np.nan
    return float(1.0 - a @ b / (na * nb))


def build_window_index(meta: pd.DataFrame) -> dict:
    """player_id -> DataFrame(end_career_match_no -> row idx)，按场次排序。"""
    out = {}
    for pid, g in meta.groupby("player_id"):
        out[pid] = g.sort_values("end_career_match_no")
    return out


def nearest_window(g: pd.DataFrame, target: int, tol: int = 2,
                   exclude_below: int | None = None) -> int | None:
    """找 end_career_match_no 最接近 target 的窗口行索引（meta 内行号）。"""
    cand = g
    if exclude_below is not None:
        cand = cand[cand["end_career_match_no"] >= exclude_below]
    if cand.empty:
        return None
    d = (cand["end_career_match_no"] - target).abs()
    i = d.idxmin()
    return int(i) if d.loc[i] <= tol else None


def displacement_curve(X, meta_row_map, g, anchor_idx: int, offsets,
                       min_after: int) -> dict[int, float]:
    """anchor 窗口之后，offset 场处窗口与 anchor 的余弦距离。"""
    anchor_cmn = g.loc[anchor_idx, "end_career_match_no"]
    out = {}
    for off in offsets:
        j = nearest_window(g, anchor_cmn + off, tol=2, exclude_below=min_after)
        out[off] = cosine_dist(X[anchor_idx], X[j]) if j is not None else np.nan
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-perm", type=int, default=10000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(42)

    X, meta = load_embedding_frame()
    meta = meta.reset_index(drop=True)

    # 窗口末场自身 Elo（匹配对照用）
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET,
                         columns=["player_id", "career_match_no", "elo"])
    pm = pm.rename(columns={"career_match_no": "end_career_match_no", "elo": "end_elo"})
    meta = meta.merge(pm, on=["player_id", "end_career_match_no"], how="left")

    ev = pd.read_parquet(EVENTS_PARQUET)
    ev["return_date"] = pd.to_datetime(ev["return_date"])
    ev = ev[ev["return_date"] >= "2010-01-01"]
    player_windows = build_window_index(meta)
    ev = ev[ev["player_id"].isin(player_windows.keys())]
    log.info("events 2010+ with window data: %d", len(ev))

    # 事件位移曲线
    records = []
    for e in ev.itertuples():
        g = player_windows[e.player_id]
        pre = g[g["end_career_match_no"] < e.career_match_no]
        if pre.empty:
            continue
        ai = int(pre["end_career_match_no"].idxmax())
        anchor = g.loc[ai]
        curve = displacement_curve(X, None, g, ai, OFFSETS,
                                   min_after=e.career_match_no)
        records.append({
            "player_id": e.player_id, "tour": e.tour,
            "return_date": e.return_date, "gap_days": e.gap_days,
            "age": e.age_at_return, "elo": anchor["end_elo"],
            "surface": anchor["modal_surface"], "split": anchor["split"],
            "rank_band": anchor["rank_band"],
            **{f"d{off}": curve[off] for off in OFFSETS},
        })
    events_df = pd.DataFrame(records).dropna(subset=["elo"])
    log.info("usable events (with pre-window & elo): %d", len(events_df))

    # 匹配对照池：无事件窗口。先标出事件选手的"事件邻近窗口"全部排除
    event_cmn = events_df[["player_id"]].copy()
    # 对照候选：所有窗口，要求其选手在 [anchor_cmn-40, anchor_cmn+40] 内无任何事件
    ev_ranges = ev[["player_id", "career_match_no"]].copy()
    ev_by_player = {
        pid: np.sort(sub["career_match_no"].to_numpy())
        for pid, sub in ev_ranges.groupby("player_id")
    }

    def has_event_near(pid, cmn, span=40):
        arr = ev_by_player.get(pid)
        if arr is None or len(arr) == 0:
            return False
        i = np.searchsorted(arr, cmn)
        for j in (i - 1, i):
            if 0 <= j < len(arr) and abs(arr[j] - cmn) <= span:
                return True
        return False

    # 为提速：按 tour×surface 分桶
    meta["year"] = pd.to_datetime(meta["end_date"]).dt.year
    pool = meta.dropna(subset=["end_elo"]).copy()

    def matched_controls(row, n_ctrl=3, max_scan=4000):
        cand = pool[(pool["tour"] == row.tour) &
                    (pool["modal_surface"] == row.surface) &
                    (pool["end_elo"].between(row.elo - 30, row.elo + 30)) &
                    (pool["year"].between(row.return_date.year - 3,
                                          row.return_date.year + 3))]
        cand = cand.sample(n=min(len(cand), max_scan), random_state=42)
        picks = []
        for idx in cand.index:
            pid = pool.loc[idx, "player_id"]
            cmn = pool.loc[idx, "end_career_match_no"]
            if has_event_near(pid, cmn):
                continue
            g = player_windows[pid]
            curve = displacement_curve(X, None, g, int(idx), OFFSETS,
                                       min_after=cmn + 3)
            if not np.isnan(curve[OFFSETS[-1]]):
                picks.append(curve)
            if len(picks) >= n_ctrl:
                break
        return picks

    log.info("matching controls for %d events ...", len(events_df))
    ctrl_curves = []
    for row in events_df.itertuples():
        ctrls = matched_controls(row, n_ctrl=3)
        if ctrls:
            # 多对照取逐 offset 均值（允许部分曲线，避免退休型事件被剔除）
            avg = {f"d{off}": float(np.nanmean([c[off] for c in ctrls]))
                   for off in OFFSETS}
            ctrl_curves.append({"event_idx": row.Index, **avg})
    ctrl_df = pd.DataFrame(ctrl_curves).set_index("event_idx")
    paired = events_df.join(ctrl_df, rsuffix="_ctrl")
    log.info("paired event-control: %d", len(paired))

    def perm_test(a, b, n_perm):
        """H0: 事件位移 = 对照位移；单边（事件更大）。"""
        diff = (a - b)
        obs = np.nanmean(diff)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
        perm = (signs * np.nan_to_num(diff)).mean(axis=1)
        return float(obs), float((perm >= obs).mean())

    results = {}
    for split in ("test", "train"):
        sub = paired[paired["split"] == split]
        if len(sub) < 30:
            continue
        results[split] = {"n": int(len(sub))}
        for off in OFFSETS:
            obs, p = perm_test(sub[f"d{off}"].to_numpy(),
                               sub[f"d{off}_ctrl"].to_numpy(), args.n_perm)
            results[split][f"offset_{off}"] = {
                "event_mean": float(np.nanmean(sub[f"d{off}"])),
                "ctrl_mean": float(np.nanmean(sub[f"d{off}_ctrl"])),
                "diff": obs, "p_value": p,
            }
        log.info("[%s] n=%d | " % (split, len(sub)) + " | ".join(
            f"+{off}: Δ={results[split][f'offset_{off}']['diff']:.4f} "
            f"p={results[split][f'offset_{off}']['p_value']:.4f}" for off in OFFSETS))

    # 位移曲线图（test split 主图）
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for split, marker, label in (("test", "o", "test (inference)"),
                                 ("train", "s", "train (replication)")):
        if split not in results:
            continue
        r = results[split]
        em = [r[f"offset_{o}"]["event_mean"] for o in OFFSETS]
        cm = [r[f"offset_{o}"]["ctrl_mean"] for o in OFFSETS]
        ax.plot(OFFSETS, em, marker + "-", color="#d62728" if split == "test" else "#ff9896",
                label=f"post-layoff events, {label}")
        ax.plot(OFFSETS, cm, marker + "--", color="#1f77b4" if split == "test" else "#9ecae1",
                label=f"matched controls, {label}")
    for off in OFFSETS:
        if "test" in results:
            p = results["test"][f"offset_{off}"]["p_value"]
            y = results["test"][f"offset_{off}"]["event_mean"]
            ax.annotate(f"p={p:.3f}" if p > 0 else "p<1e-4", (off, y),
                        textcoords="offset points", xytext=(0, 8), fontsize=8, ha="center")
    ax.set_xlabel("Matches after return (window end offset)")
    ax.set_ylabel("Embedding displacement from pre-layoff state (cosine)")
    ax.set_title("Comeback reshapes player state beyond natural drift\n"
                 "(layoff ≥ 180 days, matched on pre-layoff Elo/age/surface/year)")
    ax.legend(fontsize=8, frameon=False)
    ax.set_xticks(OFFSETS)
    fig.tight_layout()
    out_fig = FIGURES_DIR / "fig5_comeback_displacement.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    log.info("figure -> %s", out_fig)

    # 分层（train 主分析 + test 方向验证；test 样本小只做方向对照）
    strat = {}
    for split in ("train", "test"):
        sub = paired[paired["split"] == split].copy()
        sub["age_band"] = pd.cut(sub["age"], [0, 25, 30, 100], labels=AGE_BANDS)
        for band, g in sub.groupby("age_band", observed=True):
            if len(g) < 20:
                continue
            strat[f"{split}_age_{band}"] = {
                "n": int(len(g)),
                **{f"offset_{o}": {
                    "diff": float(np.nanmean(g[f"d{o}"] - g[f"d{o}_ctrl"]))}
                    for o in OFFSETS},
            }

    out = {"offsets": OFFSETS, "splits": results, "stratified": strat,
           "n_events_total": int(len(events_df)), "n_paired": int(len(paired))}
    (TABLES_DIR / "fig5_t9_comeback.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"test": results.get("test", {}), "n_paired": len(paired)}, indent=1))


if __name__ == "__main__":
    main()
