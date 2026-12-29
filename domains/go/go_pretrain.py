"""象棋跨域验证 - 步骤2：三臂预训练（damped / undamped / recon-only）。

完全复刻网球 v15/v16 配方，仅替换数据源：
- 模型 CareerTrajModelV6（d_model=512, 8 层, 8 头），n_numeric=5, n_surface=5(tc),
  n_tier=2(color), days_idx=4(days_gap)；
- 遮蔽重建 smooth-L1（全 512d 状态供下游）+ 动态子空间(后128d)动力学；
- 阻尼二阶：s(t+Δ) = s + Δ̃·v + (1-e^{-γΔ̃²})·a，Δ̃=Δ/60，γ 可学习；
  undamped 臂：s + Δ̃·v + 0.5·Δ̃²·a（无阻尼抛物线）；
  recon 臂：仅遮蔽重建（无动力学、无 NCE）；
- EMA target 0.99→0.996，temporal NCE w=0.01 τ=0.05，Δ∈{10..60} 步长 10。

用法：python go_pretrain.py --arm damped [--smoke]
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from careertraj.model_v6 import CareerTrajModelV6  # noqa: E402
from careertraj.model_v6ar import CareerTrajModelV6AR  # noqa: E402

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
WINDOW = 50
DYN_DIM = 128
DELTA_SCALE = 60.0
DELTAS = np.arange(10, 61, 10)          # 窗口 stride=10，目标端点必为 10 的倍数
EVAL_DELTAS = [10, 20, 40, 60]
PRETRAIN_END = "2021-12-31"
NUM_CHANS = ["won", "player_elo", "opp_elo", "elo_diff", "days_gap", "player_rank", "opp_rank"]


# ---------------------------------------------------------------- 数据
class ChessStore:
    """全表 numpy 化 + 每球员行区间。"""

    def __init__(self):
        df = pd.read_parquet(ROOT / "go_games_token.parquet")
        df = df.sort_values(["player", "game_no"], kind="mergesort")
        self.num = df[NUM_CHANS].to_numpy(dtype="float32")
        self.surf = df["color_idx"].to_numpy(dtype="int64")
        self.tier = df["tour_idx"].to_numpy(dtype="int64")
        players = df["player"].to_numpy()
        # 每球员连续区间
        bounds = np.flatnonzero(np.r_[True, players[1:] != players[:-1], True])
        self.range = {p: (int(bounds[i]), int(bounds[i + 1]))
                      for i, p in enumerate(players[bounds[:-1]])}
        del df, players
        log.info("store: %d games, %d players", len(self.num), len(self.range))


class HorizonPairs(Dataset):
    """anchor 窗口 + 跨度采样；anchor 与 target 都必须在预训练截止前。"""

    def __init__(self, store: ChessStore, split: str, fixed_delta: int | None = None):
        self.store = store
        self.fixed_delta = fixed_delta
        splits = json.loads((ROOT / "go_splits.json").read_text())
        keep = set(splits[split])
        win = pd.read_parquet(ROOT / "go_state_windows.parquet")
        win = win[win["player_id"].isin(keep) & (win["end_date"] <= PRETRAIN_END)]
        self.anchors: list[tuple[str, int]] = []
        self._targets: list[np.ndarray] = []
        for pid, g in win.groupby("player_id", sort=False):
            ends = np.sort(g["end_game_no"].to_numpy())
            eset = set(ends.tolist())
            for e in ends:
                e = int(e)
                if fixed_delta is not None:
                    avail = np.array([e + fixed_delta]) if e + fixed_delta in eset \
                        else None
                else:
                    avail = np.array([e + int(d) for d in DELTAS
                                      if e + int(d) in eset])
                if avail is None or len(avail) == 0:
                    continue
                self.anchors.append((pid, e))
                self._targets.append(avail)
        log.info("[%s] anchors=%d fixed_delta=%s", split, len(self.anchors),
                 fixed_delta)

    def __len__(self):
        return len(self.anchors)

    def _slice(self, pid: str, end: int) -> dict:
        lo, _ = self.store.range[pid]
        hi = lo + end                       # end_game_no 即 1-based 计数
        n = min(WINDOW, end)
        num = self.store.num[hi - n:hi]
        surf = self.store.surf[hi - n:hi]
        tier = self.store.tier[hi - n:hi]
        nan_mask = np.isnan(num)
        num = np.where(nan_mask, 0.0, num)
        if n < WINDOW:
            p = WINDOW - n
            num = np.vstack([np.zeros((p, num.shape[1]), np.float32), num])
            nan_mask = np.vstack([np.ones((p, nan_mask.shape[1]), bool), nan_mask])
            surf = np.concatenate([np.zeros(p, np.int64), surf])
            tier = np.concatenate([np.zeros(p, np.int64), tier])
            pad_mask = np.concatenate([np.ones(p, bool), np.zeros(n, bool)])
        else:
            pad_mask = np.zeros(WINDOW, bool)
        return {
            "numeric": torch.from_numpy(num.copy()),
            "nan_mask": torch.from_numpy(nan_mask.copy()),
            "surface": torch.from_numpy(surf.copy()),
            "tier": torch.from_numpy(tier.copy()),
            "pad_mask": torch.from_numpy(pad_mask.copy()),
        }

    def __getitem__(self, i: int):
        pid, e = self.anchors[i]
        avail = self._targets[i]
        tgt = e + self.fixed_delta if self.fixed_delta is not None \
            else int(avail[np.random.randint(len(avail))])
        return self._slice(pid, e), self._slice(pid, tgt), tgt - e


def collate(batch):
    def stack(items):
        return {k: torch.stack([it[k] for it in items])
                for k in ("numeric", "nan_mask", "surface", "tier", "pad_mask")}
    return (stack([b[0] for b in batch]), stack([b[1] for b in batch]),
            torch.tensor([b[2] for b in batch], dtype=torch.long))


# ---------------------------------------------------------------- 模型件
class DriftPredictor(nn.Module):
    """damped: s + Δ̃·v + (1-e^{-γΔ̃²})·a；undamped: s + Δ̃·v + 0.5·Δ̃²·a；
    first: s + Δ̃·v（一阶速度臂）。"""

    def __init__(self, d: int = DYN_DIM, hidden: int = 256, damped: bool = True,
                 order: int = 2):
        super().__init__()
        self.damped = damped
        self.order = order
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * d))
        self.log_gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x, deltas):
        v, a = self.net(x).chunk(2, dim=-1)
        dn = deltas.float().unsqueeze(-1) / DELTA_SCALE
        if self.order == 1:
            return x + dn * v
        if self.damped:
            gamma = self.log_gamma.exp().clamp(max=20.0)
            coef = 1.0 - torch.exp(-gamma * dn * dn)
        else:
            coef = 0.5 * dn * dn
        return x + dn * v + coef * a


def ar_loss(out, numeric, nan_mask):
    """recon[t] 预测 numeric[t+1]（因果注意力下只用过去）。"""
    pred = out["recon"][:, :-1]
    tgt = numeric[:, 1:]
    valid = ~nan_mask[:, 1:]
    return F.smooth_l1_loss(pred[valid], tgt[valid])


def pair_loss(pred, target):
    return F.mse_loss(F.normalize(pred, dim=-1), F.normalize(target, dim=-1))


def temporal_nce(pred, pos_state, neg_state, tau: float):
    p = F.normalize(pred, dim=-1)
    pos = (p * F.normalize(pos_state, dim=-1)).sum(-1)
    neg = (p * F.normalize(neg_state, dim=-1)).sum(-1)
    return F.softplus((neg - pos) / tau).mean()


# ---------------------------------------------------------------- 训练
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["damped", "undamped", "recon", "first", "ar"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_name = f"go_{args.arm}"

    store = ChessStore()
    ds_tr = HorizonPairs(store, "train")
    ds_va = {d: HorizonPairs(store, "val", fixed_delta=d) for d in EVAL_DELTAS}
    # 锚点子抽样：数据量约为网球 9 倍，抽 20 万锚点保持 epoch 时长与网球相当
    rng = np.random.default_rng(42)
    if len(ds_tr.anchors) > 200_000:
        idx = rng.choice(len(ds_tr.anchors), 200_000, replace=False)
        ds_tr.anchors = [ds_tr.anchors[i] for i in idx]
        ds_tr._targets = [ds_tr._targets[i] for i in idx]
    for d in ds_va:
        if len(ds_va[d].anchors) > 20_000:
            idx = rng.choice(len(ds_va[d].anchors), 20_000, replace=False)
            ds_va[d].anchors = [ds_va[d].anchors[i] for i in idx]
            ds_va[d]._targets = [ds_va[d]._targets[i] for i in idx]
    log.info("subsampled train anchors=%d", len(ds_tr.anchors))
    if args.smoke:
        ds_tr.anchors, ds_tr._targets = ds_tr.anchors[:2000], ds_tr._targets[:2000]
        for d in ds_va:
            ds_va[d].anchors = ds_va[d].anchors[:200]
            ds_va[d]._targets = ds_va[d]._targets[:200]
        args.epochs = 2

    bs = 256
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, collate_fn=collate,
                       num_workers=0, drop_last=True)
    dl_va = {d: DataLoader(v, batch_size=bs, shuffle=False, collate_fn=collate)
             for d, v in ds_va.items()}

    ModelCls = CareerTrajModelV6AR if args.arm == "ar" else CareerTrajModelV6
    online = ModelCls(
        n_numeric=len(NUM_CHANS), n_surface=2, n_tier=201,
        d_model=512, n_layers=8, n_heads=8, dim_ff=2048, dropout=0.1,
        max_len=128, proj_dim=128, days_idx=4, init_half_life=15.0).to(device)
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    has_dyn = args.arm != "recon"
    predictor = DriftPredictor(DYN_DIM, damped=(args.arm == "damped"), order=(1 if args.arm == "first" else 2)).to(device)
    nce_w, nce_tau = 0.01, 0.05
    mask_ratio = 0.15
    log.info("arm=%s dyn=%s | anchors=%d | epochs=%d", args.arm, has_dyn,
             len(ds_tr), args.epochs)

    params = list(online.parameters()) + (list(predictor.parameters())
                                          if has_dyn else [])
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    total_epochs = args.epochs
    spe = len(dl_tr)
    total_steps = total_epochs * spe
    warmup = 500

    def lr_at(step):
        if step < warmup:
            return 3e-4 * step / max(warmup, 1)
        t = (step - warmup) / max(total_steps - warmup, 1)
        return 3e-4 * 0.5 * (1 + math.cos(math.pi * t))

    best_val = float("inf")
    ckpt_path = ROOT / f"{run_name}_best.pt"
    history = []

    def forward_batch(cur, tgt, deltas, train: bool):
        if args.arm == "ar":
            out_o = online(cur["numeric"], cur["surface"], cur["tier"],
                           pad_mask=cur["pad_mask"])
            l_ar = ar_loss(out_o, cur["numeric"], cur["nan_mask"])
            return l_ar, torch.zeros((), device=device), torch.zeros((), device=device), l_ar
        out_o = online(cur["numeric"], cur["surface"], cur["tier"],
                       pad_mask=cur["pad_mask"])
        with torch.no_grad():
            out_t = target(tgt["numeric"], tgt["surface"], tgt["tier"],
                           pad_mask=tgt["pad_mask"])
        so, st = out_o["state"][:, -DYN_DIM:], out_t["state"][:, -DYN_DIM:]
        if has_dyn:
            pred = predictor(so, deltas)
            l_pair = pair_loss(pred, st.detach())
            if train:
                l_nce = temporal_nce(pred, st.detach(), so.detach(), nce_tau)
                loss = l_pair + nce_w * l_nce
            else:
                l_nce, loss = torch.zeros(1), l_pair
        else:
            l_pair = pair_loss(so, st)   # 记录用，不进 loss
            l_nce, loss = torch.zeros(1), torch.zeros((), device=device)
        num = cur["numeric"]
        mr = torch.rand(num.shape[:2], device=device) < mask_ratio
        out_m = online(num, cur["surface"], cur["tier"], masked_positions=mr,
                       pad_mask=cur["pad_mask"])
        valid = ~cur["nan_mask"]
        l_mask = F.smooth_l1_loss(out_m["recon"][valid], num[valid])
        loss = loss + l_mask
        return loss, l_pair, l_nce, l_mask

    for ep in range(1, total_epochs + 1):
        t0 = time.time()
        online.train(); predictor.train()
        tr = np.zeros(4)
        nb = 0
        for step, (cur, tgt, deltas) in enumerate(dl_tr):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * spe - spe + step)
            cur = {k: v.to(device) for k, v in cur.items()}
            tgt = {k: v.to(device) for k, v in tgt.items()}
            deltas = deltas.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, l_pair, l_nce, l_mask = forward_batch(cur, tgt, deltas, True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            m = 0.99 + (0.996 - 0.99) * ep / total_epochs
            with torch.no_grad():
                for pt, po in zip(target.parameters(), online.parameters()):
                    pt.mul_(m).add_(po.detach(), alpha=1 - m)
                for bt, bo in zip(target.buffers(), online.buffers()):
                    bt.copy_(bo)
            tr += [float(loss.detach()), float(l_pair), float(l_nce),
                   float(l_mask)]
            nb += 1
        online.eval(); predictor.eval()
        va = {}
        with torch.no_grad():
            for d, dl in dl_va.items():
                s, nv = 0.0, 0
                for cur, tgt, deltas in dl:
                    cur = {k: v.to(device) for k, v in cur.items()}
                    tgt = {k: v.to(device) for k, v in tgt.items()}
                    out_o = online(cur["numeric"], cur["surface"], cur["tier"],
                                   pad_mask=cur["pad_mask"])
                    out_t = online(tgt["numeric"], tgt["surface"], tgt["tier"],
                                   pad_mask=tgt["pad_mask"])
                    so = out_o["state"][:, -DYN_DIM:]
                    st = out_t["state"][:, -DYN_DIM:]
                    if has_dyn:
                        pred = predictor(so, deltas.to(device))
                        s += float(pair_loss(pred, st))
                    else:
                        s += float(pair_loss(so, st))
                    nv += 1
                va[d] = s / max(nv, 1)
        if args.arm == "ar":
            # AR 臂：用 val 窗口上的自回归损失选型
            s, nv = 0.0, 0
            with torch.no_grad():
                for cur, tgt, deltas in dl_va[EVAL_DELTAS[0]]:
                    cur = {k: v.to(device) for k, v in cur.items()}
                    out_o = online(cur["numeric"], cur["surface"], cur["tier"],
                                   pad_mask=cur["pad_mask"])
                    s += float(ar_loss(out_o, cur["numeric"], cur["nan_mask"]))
                    nv += 1
            va_in = s / max(nv, 1)
        tr /= max(nb, 1)
        va_in = float(np.mean([va[d] for d in EVAL_DELTAS]))
        gm = float(predictor.log_gamma.exp()) if args.arm == "damped" else float("nan")
        log.info("epoch %d/%d | train %.4f pair %.4f nce %.4f mask %.4f | "
                 "val %.5f %s | gamma %.2f | %ds",
                 ep, total_epochs, tr[0], tr[1], tr[2], tr[3], va_in,
                 {d: round(v, 5) for d, v in va.items()}, gm,
                 int(time.time() - t0))
        history.append({"epoch": ep, "train": float(tr[0]), "val": va_in,
                        "val_by_delta": {str(d): v for d, v in va.items()}})
        if (has_dyn or args.arm == "ar") and va_in < best_val:
            best_val = va_in
            ckpt = {"model": online.state_dict(), "arm": args.arm,
                    "epoch": ep, "val": va_in,
                    "n_numeric": len(NUM_CHANS)}
            if has_dyn:
                ckpt["predictor"] = predictor.state_dict()
            torch.save(ckpt, ckpt_path)
        elif not has_dyn:   # recon 臂无 val 指标，每 epoch 覆盖保存
            torch.save({"model": online.state_dict(), "arm": args.arm,
                        "epoch": ep, "val": va_in,
                        "n_numeric": len(NUM_CHANS)}, ckpt_path)
    (ROOT / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history}, indent=1))
    log.info("done arm=%s best_val=%.5f ckpt=%s", args.arm, best_val, ckpt_path)


if __name__ == "__main__":
    main()
