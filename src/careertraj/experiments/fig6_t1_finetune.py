"""Fig 6 / T1 加强版：基座微调 + 序列数据增强 + 嵌套选手级 CV。

与 fig6_t1.py 的差异：
- 不再只读冻结嵌入；直接把 v2 基座接到选手级序列任务上：
  选手 = 前 7 个 state 窗口，每个窗口 = 20 场 token 序列，共享基座编码为 state，
  再经小型双向 GRU + attention pooling 输出 Top-N 概率。
- 微调档位：freeze（只训 head）/ last2（解冻最后 2 个 block + final_norm）/ full。
- 增强（仅训练折）：窗口数随机裁剪到 3..7、窗口 dropout、token mask（复用 mask_token）、
  数值通道高斯噪声。评估折永不增强。
- 评估：外层重复分层 5 折；每个外折内再做 80/20 内层验证做 early stopping，
  完全选手级，报告 pooled OOF AUC。

用法：
  python -m careertraj.experiments.fig6_t1_finetune --modes freeze last2 --aug 0 1 --repeats 2
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from ..dataset import WindowTokenDataset
from ..embed import build_model
from ..paths import RESULTS_DIR, STATE_WINDOWS_PARQUET, TABLES_DIR
from .fig6_t1 import build_labels

log = logging.getLogger("fig6_t1_finetune")
CKPT = RESULTS_DIR / "checkpoints" / "pretrain_v2_best.pt"


class TemporalHead(nn.Module):
    """窗口 state 序列 -> 二分类 logit。小容量，防 362 样本过拟合。"""

    def __init__(self, d_model: int = 512, hidden: int = 128, dropout: float = 0.4):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.GELU(),
                                 nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

    def forward(self, H: torch.Tensor, wmask: torch.Tensor) -> torch.Tensor:
        # H: [B, W, D]; wmask: [B, W] True=有效窗口
        z = self.inp(H) * wmask.unsqueeze(-1)
        o, _ = self.gru(z)
        logits = self.att(o).squeeze(-1).masked_fill(~wmask, -1e9)
        a = torch.softmax(logits, dim=1).unsqueeze(-1)
        pooled = (o * a).sum(dim=1)
        return self.out(pooled).squeeze(-1)


class PlayerWindowDataset:
    """选手 -> 窗口 token 序列（复用 WindowTokenDataset 的归一化与切片）。
    window_end=None: 前 7 个窗口（≈前 50 场）；否则取 end_career_match_no<=window_end。"""

    def __init__(self, window_size: int, window_end: int | None = None,
                 max_windows: int = 7, windows_name: str = "state_windows_2005.parquet"):
        windows_path = str(STATE_WINDOWS_PARQUET.with_name(windows_name))
        self.ds = WindowTokenDataset("all", window_size, clusters=None,
                                     windows_path=windows_path)
        win = self.ds.windows.sort_values(["player_id", "end_career_match_no"])
        self.player_windows: dict[str, list[int]] = {}
        for pid, g in win.groupby("player_id"):
            if window_end is not None:
                idx = g[g["end_career_match_no"] <= window_end].index.to_numpy()
            else:
                idx = g.index.to_numpy()[:max_windows]
            if len(idx) >= 3:
                self.player_windows[str(pid)] = [int(i) for i in idx]

    def items(self, pid: str) -> list[dict]:
        return [self.ds[i] for i in self.player_windows[pid]]


def collate_players(batch: list[tuple[list[dict], float]], augment: bool,
                    rng: np.random.Generator, token_mask_ratio: float = 0.10,
                    noise_std: float = 0.05, win_drop: float = 0.10):
    """返回 padded batch：numeric [B,W,L,C]、surface/tier [B,W,L]、wmask [B,W]、tokmask [B,W,L]。"""
    W = max((rng.integers(3, len(items) + 1) if augment else len(items)) for items, _ in batch)
    B = len(batch)
    L, C = batch[0][0][0]["numeric"].shape
    numeric = torch.zeros(B, W, L, C)
    surface = torch.zeros(B, W, L, dtype=torch.long)
    tier = torch.zeros(B, W, L, dtype=torch.long)
    opp = torch.zeros(B, W, L, dtype=torch.long)
    pad = torch.zeros(B, W, L, dtype=torch.bool)
    wmask = torch.zeros(B, W, dtype=torch.bool)
    tokmask = torch.zeros(B, W, L, dtype=torch.bool)
    y = torch.tensor([b[1] for b in batch], dtype=torch.float32)
    for bi, (items, _) in enumerate(batch):
        n = int(rng.integers(3, len(items) + 1)) if augment else len(items)
        keep = list(range(n))
        if augment:
            keep = [k for k in keep if rng.random() >= win_drop] or [0, 1, 2]
            keep = sorted(keep)[:W]
        for wi, k in enumerate(keep):
            it = items[k]
            num = it["numeric"]
            if augment:
                num = num + torch.randn(num.shape, generator=torch.Generator().manual_seed(
                    int(rng.integers(0, 2**31 - 1)))) * noise_std
                tokmask[bi, wi] = torch.from_numpy(
                    rng.random(L) < token_mask_ratio)
            numeric[bi, wi] = num
            surface[bi, wi] = it["surface"]
            tier[bi, wi] = it["tier"]
            opp[bi, wi] = it.get("opp_idx", 0)
            pad[bi, wi] = it.get("pad_mask", 0)
            wmask[bi, wi] = True
    return {"numeric": numeric, "surface": surface, "tier": tier, "opp": opp,
            "pad": pad, "wmask": wmask, "tokmask": tokmask, "y": y}


def set_trainable(model: torch.nn.Module, mode: str) -> None:
    for p in model.parameters():
        p.requires_grad = False
    if mode == "freeze":
        return
    if mode == "last2":
        mods = list(model.blocks[-2:]) + [model.final_norm]
    elif mode == "full":
        mods = [model]
    else:
        raise ValueError(mode)
    for m in mods:
        for p in m.parameters():
            p.requires_grad = True


def forward_states(model, batch, device, augment: bool) -> torch.Tensor:
    numeric = batch["numeric"].to(device)
    surface = batch["surface"].to(device)
    tier = batch["tier"].to(device)
    wmask = batch["wmask"].to(device)
    tokmask = batch["tokmask"].to(device) if augment else None
    B, W, L, C = numeric.shape
    kw = {}
    if hasattr(model, "opp_emb"):
        kw["opp"] = batch["opp"].to(device).view(B * W, L)
    if hasattr(model, "decay_theta"):
        kw["pad_mask"] = batch["pad"].to(device).view(B * W, L)
    out = model(
        numeric.view(B * W, L, C),
        surface.view(B * W, L),
        tier.view(B * W, L),
        masked_positions=tokmask.view(B * W, L) if tokmask is not None else None,
        **kw,
    )
    return out["state"].view(B, W, -1), wmask


@torch.no_grad()
def predict_probs(model, head, data: PlayerWindowDataset, players: list[str],
                  y: np.ndarray, device: str, batch_size: int = 16) -> np.ndarray:
    model.eval(); head.eval()
    preds = np.zeros(len(players), dtype=float)
    for s in range(0, len(players), batch_size):
        chunk = players[s:s + batch_size]
        batch = collate_players([(data.items(p), 0.0) for p in chunk],
                                augment=False, rng=np.random.default_rng(0))
        H, wmask = forward_states(model, batch, device, augment=False)
        logits = head(H, wmask)
        preds[s:s + len(chunk)] = torch.sigmoid(logits).cpu().numpy()
    return preds


def train_one_fold(model, head, data: PlayerWindowDataset, tr_players: list[str],
                   ytr: np.ndarray, device: str, mode: str, augment: bool,
                   seed: int, max_epochs: int = 60, patience: int = 12,
                   lr_base: float | None = None) -> tuple:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(tr_players))
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=seed,
                                      stratify=ytr)
    tr_p = [tr_players[i] for i in tr_idx]
    va_p = [tr_players[i] for i in va_idx]
    y_tr = ytr[tr_idx]; y_va = ytr[va_idx]

    set_trainable(model, mode)
    base_params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": head.parameters(), "lr": 1e-3, "weight_decay": 1e-2}]
    if base_params:
        lr_b = lr_base if lr_base is not None else (1e-5 if mode != "full" else 3e-6)
        groups.append({"params": base_params, "lr": lr_b,
                       "weight_decay": 1e-2})
    opt = torch.optim.AdamW(groups)
    neg, pos = float((y_tr == 0).sum()), float((y_tr == 1).sum())
    pos_weight = torch.tensor(min(neg / max(pos, 1.0), 3.0), device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auc, best_state, bad = -np.inf, None, 0
    for ep in range(max_epochs):
        model.train(); head.train()
        order = rng.permutation(len(tr_p))
        for s in range(0, len(order), 16):
            sel = order[s:s + 16]
            batch = collate_players([(data.items(tr_p[i]), float(y_tr[i])) for i in sel],
                                    augment=augment, rng=rng)
            H, wmask = forward_states(model, batch, device, augment=augment)
            logits = head(H, wmask)
            loss = lossf(logits, batch["y"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(head.parameters()) + base_params, 1.0)
            opt.step()
        p_va = predict_probs(model, head, data, va_p, y_va, device)
        auc = roc_auc_score(y_va, p_va) if len(np.unique(y_va)) > 1 else 0.5
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = (copy.deepcopy(model.state_dict()),
                          copy.deepcopy(head.state_dict()))
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state[0]); head.load_state_dict(best_state[1])
    return model, head, best_auc


def run_mode(target: str, players: list[str], y: np.ndarray, data: PlayerWindowDataset,
             ckpt: dict, device: str, mode: str, augment: bool, repeats: int,
             rng: np.random.Generator, lr_base: float | None = None) -> np.ndarray:
    oof = np.zeros(len(players)); cnt = np.zeros(len(players), dtype=int)
    d_model = ckpt["cfg"]["model"]["d_model"]
    for r in range(repeats):
        skf = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(0, 2**31 - 1)))
        for fold, (tr, te) in enumerate(skf.split(np.zeros(len(players)), y)):
            model = build_model(ckpt, device)
            head = TemporalHead(d_model=d_model).to(device)
            tr_p = [players[i] for i in tr]
            t0 = time.time()
            model, head, inner_auc = train_one_fold(
                model, head, data, tr_p, y[tr], device, mode, augment,
                seed=int(rng.integers(0, 2**31 - 1)), lr_base=lr_base)
            p = predict_probs(model, head, data, [players[i] for i in te], y[te], device)
            oof[te] += p; cnt[te] += 1
            log.info("%s | %s aug=%d r%d f%d | inner %.4f | %.0fs",
                     target, mode, int(augment), r, fold, inner_auc, time.time() - t0)
    return oof / cnt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["freeze", "last2"],
                    choices=["freeze", "last2", "full"])
    ap.add_argument("--aug", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--targets", nargs="+", default=["top20", "top10"])
    ap.add_argument("--out", default="fig6_t1_finetune.json")
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--window-end", type=int, default=None,
                    help="只用 end_career_match_no<=W 的窗口（默认 None=前7窗）")
    ap.add_argument("--max-windows", type=int, default=7,
                    help="每选手最多用几个窗口（默认 7；v6 长窗口可减到 3）")
    ap.add_argument("--lr-base", type=float, default=None,
                    help="基座学习率（默认 last2=1e-5 / full=3e-6）")
    ap.add_argument("--tag", default="", help="输出 npy 的额外标签（防覆盖）")
    ap.add_argument("--windows-name", default="state_windows_2005.parquet",
                    help="T1 队列窗口表文件名（v7 用 state_windows_2005_v2.parquet）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s", device)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ck_tag = next((t for t in ("v6", "v5", "v4", "v3") if t in args.ckpt), "v2")
    if args.tag:
        ck_tag += f"_{args.tag}"
    if args.window_end:
        ck_tag += f"_w{args.window_end}"
    data = PlayerWindowDataset(ckpt["cfg"]["data"]["window_size"],
                               window_end=args.window_end,
                               max_windows=args.max_windows,
                               windows_name=args.windows_name)
    lab = build_labels()
    lab.index = lab.index.astype(str)
    first = pd.to_datetime(lab["first_match_date"])
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    players = [p for p in cohort if p in data.player_windows]
    lab = lab.loc[players]
    log.info("players with windows: %d", len(players))

    results = {"n_players": len(players), "modes": args.modes, "aug": args.aug,
               "repeats": args.repeats, "targets": {}}
    for target in args.targets:
        y = lab[target].to_numpy()
        results["targets"][target] = {}
        for mode in args.modes:
            for aug in args.aug:
                p = run_mode(target, players, y, data, ckpt, device, mode,
                             bool(aug), args.repeats, rng, lr_base=args.lr_base)
                auc = float(roc_auc_score(y, p))
                key = f"{mode}_aug{aug}_{ck_tag}"
                results["targets"][target][key] = {"auc": auc}
                np.save(TABLES_DIR / f"fig6_t1_ft_{target}_{key}.npy", p)
                log.info("== %s %s pooled OOF AUC %.4f ==", target, key, auc)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / args.out).write_text(json.dumps(results, indent=1))
    print(json.dumps(results["targets"], indent=1))


if __name__ == "__main__":
    main()
