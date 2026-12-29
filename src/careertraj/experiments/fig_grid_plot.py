"""历史长度 x 预测距离 网格主图：嵌入 R2 热力图 + 相对最优基线的增益。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..paths import TABLES_DIR, FIGURES_DIR
RES = TABLES_DIR / "fig_grid_history_horizon.json"
OUT = FIGURES_DIR / "fig_grid_history_horizon.png"

data = json.loads(RES.read_text())
bins = ["1-5", "6-10", "11-20", "21-40"]
looks = [5, 20, 40, 60]

grid, bl = data["grid"], data["baselines"]
ours = np.array([[grid[b][f"L{l}"]["r2"] for b in bins] for l in looks])
et = np.array([bl[b]["hand_et"]["r2"] for b in bins])
elo = np.array([bl[b]["elo_surf"]["r2"] for b in bins])
base = np.maximum(et, elo)
delta = ours - base[None, :]

lo = np.array([[grid[b][f"L{l}"]["lo"] for b in bins] for l in looks])
hi = np.array([[grid[b][f"L{l}"]["hi"] for b in bins] for l in looks])
base_hi = np.array([max(bl[b]["hand_et"]["hi"], bl[b]["elo_surf"]["hi"]) for b in bins])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bp", ["#f7f4ee", "#c9d8f0", "#5b83c4", "#1f3a6e"])
im = axes[0].imshow(ours, cmap=cmap, vmin=0, vmax=0.16, aspect="auto")
for i in range(4):
    for j in range(4):
        sig = lo[i, j] > base_hi[j]
        axes[0].text(j, i, f"{ours[i, j]:.3f}" + ("*" if sig else ""),
                     ha="center", va="center",
                     color="white" if ours[i, j] > 0.09 else "#1f3a6e",
                     fontsize=12, fontweight="bold")
axes[0].set_xticks(range(4), [f"+{b}" for b in bins])
axes[0].set_yticks(range(4), looks)
axes[0].set_xlabel("Horizon: future matches (win rate)")
axes[0].set_ylabel("Lookback: past L matches")
axes[0].set_title("(a) CareerTraj embedding  $R^2$", fontsize=12)
fig.colorbar(im, ax=axes[0], shrink=0.85)

cmap2 = matplotlib.colors.LinearSegmentedColormap.from_list(
    "d", ["#fdf0ec", "#f2b8a0", "#c0512f"])
im2 = axes[1].imshow(delta, cmap=cmap2, vmin=0, vmax=0.09, aspect="auto")
for i in range(4):
    for j in range(4):
        axes[1].text(j, i, f"+{delta[i, j]:.3f}", ha="center", va="center",
                     color="white" if delta[i, j] > 0.05 else "#7a2c14",
                     fontsize=12, fontweight="bold")
axes[1].set_xticks(range(4), [f"+{b}" for b in bins])
axes[1].set_yticks(range(4), looks)
axes[1].set_xlabel("Horizon: future matches (win rate)")
axes[1].set_ylabel("Lookback: past L matches")
axes[1].set_title("(b) Gain over best baseline (hand+ET / surface-Elo)", fontsize=12)
fig.colorbar(im2, ax=axes[1], shrink=0.85)

for ax in axes:
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="minor", length=0)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved", OUT)
