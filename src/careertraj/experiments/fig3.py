"""Fig 3｜跨源对齐：MCP 逐拍特征给风格簇做功能注释（对标蛋白组对齐）。

流程：
1. MCP（m+w）统计表聚合出选手级逐拍特征（2010+，ratio-of-sums）：
   snv_freq / net_freq / rally_mean / rally_long_share /
   slice_share / volley_share / dropshot_share
2. 选手 -> 窗口众数风格簇（Fig 2 落盘的 style_clusters.parquet）；
3. 每簇 vs 其余：Mann-Whitney U，全特征×簇 BH 校正；门槛：每簇 ≥2 个显著特征（p<0.01）；
4. 产出注释表 + 簇×特征热图。

已知偏差：MCP 覆盖偏精英男子（规格书 §10 备案，partial-coverage 分析）。

用法：python -m careertraj.experiments.fig3
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

from ..paths import FIGURES_DIR, PROCESSED_DIR, RAW_DIR, TABLES_DIR, PLAYER_MATCHES_PARQUET

log = logging.getLogger("fig3")

MCP = RAW_DIR / "mcp"
FEATURES = ["snv_freq", "net_freq", "rally_mean", "rally_long_share",
            "slice_share", "volley_share", "dropshot_share"]
RALLY_MID = {"1-3": 2.0, "4-6": 5.0, "7-9": 8.0, "10": 12.0}


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z]", "", s.lower())


def load_mcp_player_features() -> pd.DataFrame:
    """聚合 MCP 到选手级（两巡回赛合并，行=选手，列=FEATURES）。"""
    frames = []
    for sex, tour in (("m", "ATP"), ("w", "WTA")):
        matches = pd.read_csv(MCP / f"charting-{sex}-matches.csv",
                              usecols=["match_id", "Date"])
        matches["Date"] = pd.to_numeric(matches["Date"], errors="coerce")
        matches = matches[matches["Date"] >= 20100101][["match_id"]]

        ov = pd.read_csv(MCP / f"charting-{sex}-stats-Overview.csv",
                         usecols=["match_id", "player", "serve_pts"])
        snv = pd.read_csv(MCP / f"charting-{sex}-stats-SnV.csv",
                          usecols=["match_id", "player", "snv_pts"])
        net = pd.read_csv(MCP / f"charting-{sex}-stats-NetPoints.csv",
                          usecols=["match_id", "player", "net_pts", "total_shots"])
        rally = pd.read_csv(MCP / f"charting-{sex}-stats-Rally.csv",
                            usecols=["match_id", "server", "row", "pts"])
        shots = pd.read_csv(MCP / f"charting-{sex}-stats-ShotTypes.csv",
                            usecols=["match_id", "player", "row", "shots"])

        ov = ov.merge(matches, on="match_id")
        snv = snv.merge(matches, on="match_id")
        net = net.merge(matches, on="match_id")
        rally = rally.merge(matches, on="match_id")
        shots = shots.merge(matches, on="match_id")

        serve = ov.groupby("player")["serve_pts"].sum()
        snv_pts = snv.groupby("player")["snv_pts"].sum()
        net_g = net.groupby("player")[["net_pts", "total_shots"]].sum()

        rb = rally[rally["row"].isin(RALLY_MID)].copy()
        rb["mid"] = rb["row"].map(RALLY_MID)
        rb["wgt"] = rb["mid"] * rb["pts"]
        rg = rb.groupby("server")[["wgt", "pts"]].sum()
        long_share = (rb[rb["row"].isin(["7-9", "10"])].groupby("server")["pts"].sum()
                      / rg["pts"])

        tot = shots[shots["row"] == "Total"].groupby("player")["shots"].sum()
        def shot_share(code):
            return (shots[shots["row"] == code].groupby("player")["shots"].sum()
                    .reindex(tot.index, fill_value=0) / tot)

        df = pd.DataFrame({
            "snv_freq": snv_pts.reindex(serve.index, fill_value=0) / serve,
            "net_freq": net_g["net_pts"] / net_g["total_shots"] * 100.0,
            "rally_mean": rg["wgt"] / rg["pts"],
            "rally_long_share": long_share,
            "slice_share": shot_share("Sl"),
            "volley_share": shot_share("Vo") + shot_share("Ov"),
            "dropshot_share": shot_share("Dr"),
            "tour": tour,
            "n_mcp_matches": ov.groupby("player")["serve_pts"].size(),
        }).reset_index().rename(columns={"index": "player", "server": "player"})
        # 统一选手列名（部分表 groupby key 叫 server/serve 之外的别名）
        if "player" not in df.columns:
            df = df.rename(columns={df.columns[0]: "player"})
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["name_key"] = out["player"].map(_norm)
    return out


def map_to_clusters(mcp: pd.DataFrame) -> pd.DataFrame:
    """MCP 选手 -> 我方 player_id -> 众数风格簇。"""
    sc = pd.read_parquet(PROCESSED_DIR / "style_clusters.parquet")
    modal = (sc.groupby("player_id")["cluster"]
               .agg(lambda s: s.mode().iloc[0]).rename("modal_cluster"))
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET, columns=["player_id", "player_name", "tour"])
    players = pm.drop_duplicates("player_id")
    players["name_key"] = players["player_name"].map(_norm)
    merged = mcp.merge(
        players[["player_id", "name_key", "tour"]],
        on=["name_key", "tour"], how="inner",
    ).merge(modal, on="player_id", how="inner")
    return merged


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    mcp = load_mcp_player_features()
    log.info("MCP players with features: %d", len(mcp))
    df = map_to_clusters(mcp)
    log.info("mapped to style clusters: %d players (%d clusters)",
             len(df), df.modal_cluster.nunique())

    # 显著性：簇 vs 其余，每特征 MWU + 全局 BH
    rows = []
    for c in sorted(df.modal_cluster.unique()):
        in_c = df[df.modal_cluster == c]
        out_c = df[df.modal_cluster != c]
        for f in FEATURES:
            a, b = in_c[f].dropna(), out_c[f].dropna()
            if len(a) < 10:
                p = np.nan
            else:
                p = mannwhitneyu(a, b, alternative="two-sided").pvalue
            rows.append({"cluster": c, "feature": f, "n_players": len(a),
                         "cluster_mean": float(a.mean()) if len(a) else np.nan,
                         "rest_mean": float(b.mean()) if len(b) else np.nan,
                         "p_raw": p})
    res = pd.DataFrame(rows)
    ok = res["p_raw"].notna()
    res.loc[ok, "p_bh"] = false_discovery_control(res.loc[ok, "p_raw"], method="bh")
    res["significant"] = res["p_bh"] < 0.01
    res["effect"] = res["cluster_mean"] - res["rest_mean"]

    sig_per_cluster = res.groupby("cluster")["significant"].sum()
    n_pass = int((sig_per_cluster >= 2).sum())
    log.info("clusters with >=2 significant features (BH p<0.01): %d/%d",
             n_pass, len(sig_per_cluster))

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(TABLES_DIR / "fig3_cluster_annotation.csv", index=False)

    # 热图：簇 × 特征（z-score 后的簇均值），显著格子加 *
    piv = df.groupby("modal_cluster")[FEATURES].mean()
    z = (piv - df[FEATURES].mean()) / df[FEATURES].std()
    sig = res.pivot(index="cluster", columns="feature", values="significant").reindex(
        index=piv.index, columns=FEATURES).fillna(False)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels([f"C{c} (n={int((df.modal_cluster == c).sum())})"
                        for c in piv.index], fontsize=9)
    for i, c in enumerate(piv.index):
        for j, f in enumerate(FEATURES):
            if sig.loc[c, f]:
                ax.text(j, i, "*", ha="center", va="center", fontsize=14,
                        color="black", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="z-score vs all players")
    ax.set_title("Style clusters annotated by Match Charting Project point-level features\n"
                 "(* = significant vs rest, BH-adjusted p < 0.01)", fontsize=11)
    fig.tight_layout()
    out_fig = FIGURES_DIR / "fig3_mcp_annotation_heatmap.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    log.info("figure -> %s", out_fig)

    summary = {
        "n_mcp_players": int(len(df)),
        "n_clusters_covered": int(df.modal_cluster.nunique()),
        "clusters_with_2plus_sig": n_pass,
        "threshold": "BH p<0.01, >=2 features per cluster",
        "pass": n_pass == len(sig_per_cluster),
    }
    (TABLES_DIR / "fig3_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
