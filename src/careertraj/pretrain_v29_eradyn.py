"""CareerTraj v29-eradyn：时代调制动力学（era-modulated dynamics）。

动机：v26 证明时代信息对精英端有真实收益（3/3 种子一致），v27/v28
证明可学习的邻居传播打不过手工时代统计。两版都把时代信息只放在
编码器输入端，动力学预测器看不到时代上下文。

v29 单变量改动：DualClockPredictor 的两个速度场经 era 向量 FiLM 调制，
即生涯被建模为参数随时代协变量变化的非平稳动力系统——
"同样的一阶状态，在不同时代预测不同的未来轨迹"。
编码器、era token、掩码重建、NCE、训练协议全部与 v26 一致。

探针仅监控（top5/10/20/slam），checkpoint 选择仍按 val(in)，与 v26 可比。
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from . import pretrain_v15
from .paths import PROCESSED_DIR, PROJECT_ROOT, RESULTS_DIR
from .pretrain_v14 import temporal_nce
from .pretrain_v15 import DYN_DIM, pair_loss_dyn
from .pretrain_v18 import DAY_SCALE, DUAL
from .pretrain_v26_era import (K_ERA, EraModelV6, EraPairDataset,
                               build_model_era, collate_era)

log = logging.getLogger(__name__)

DELTA_SCALE = pretrain_v15.DELTA_SCALE


class EraModPredictor(nn.Module):
    """ŝ = s + (Δm/60)·v_m(s,e) + (Δd/180)·v_d(s,e)；v 经 FiLM(e) 调制。"""

    def __init__(self, d: int = DYN_DIM, hidden: int = 256,
                 n_era: int = K_ERA):
        super().__init__()
        self.hidden = hidden
        self.era_proj = nn.Sequential(
            nn.Linear(n_era, 64), nn.GELU(),
            nn.Linear(64, 4 * hidden))  # γm βm γd βd
        # 与 DualClockPredictor 同容量的主干
        self.vm = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d))
        self.vd = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d))
        # FiLM 注入点：第二层 GELU 之后做逐通道缩放平移不可行（Sequential），
        # 改为首层输出上调制：h' = h1 ⊙ (1+γ) + β 后走后两层。
        self.vm_head = self.vm[0:2]          # Linear+GELU
        self.vm_tail = self.vm[2:]           # Linear+GELU+Linear
        self.vd_head = self.vd[0:2]
        self.vd_tail = self.vd[2:]
        nn.init.zeros_(self.era_proj[-1].weight)
        nn.init.zeros_(self.era_proj[-1].bias)  # 初始等价于无调制

    def _film(self, x, head, tail, gamma, beta):
        h = head(x)
        h = h * (1.0 + gamma) + beta
        return tail(h)

    def forward(self, x, deltas, era):
        gm, bm, gd, bd = self.era_proj(era).chunk(4, dim=-1)
        dm = deltas[:, 0].float().unsqueeze(-1) / DELTA_SCALE
        out = x + dm * self._film(x, self.vm_head, self.vm_tail, gm, bm)
        if DUAL:
            dd = deltas[:, 1].float().unsqueeze(-1) / DAY_SCALE
            out = out + dd * self._film(x, self.vd_head, self.vd_tail, gd, bd)
        return out


def build_probe_set(ds: EraPairDataset, device: str, n: int = 1500):
    """train 内部探针子集：前 50 场窗口 + best_rank/大满贯标签（无泄漏）。"""
    from .experiments.fig6_t1 import build_labels
    from .paths import PLAYER_MATCHES_PARQUET
    lab = build_labels()
    lab.index = lab.index.astype(str)
    pm = pd.read_parquet(PLAYER_MATCHES_PARQUET,
                         columns=["player_id", "tier", "round", "won"])
    pm["player_id"] = pm["player_id"].astype(str)
    slam = pm[(pm["tier"] == "G") & (pm["round"] == "F") & (pm["won"] == 1)]
    slam = slam.groupby("player_id").size()
    rng = np.random.default_rng(0)
    items = []
    pids = [p for p in ds._by_player.keys() if p in lab.index]
    rng.shuffle(pids)
    for pid in pids:
        g = ds._by_player[pid]
        if len(g) < 55:
            continue
        br = lab.loc[pid, "best_rank"]
        if not np.isfinite(br):
            continue
        it = ds._slice(pid, 50)
        items.append((it, int(br), int(slam.get(pid, 0))))
        if len(items) >= n:
            break
    nums = torch.stack([torch.from_numpy(it[0]["numeric"])
                        if isinstance(it[0]["numeric"], np.ndarray)
                        else it[0]["numeric"] for it in items]).to(device)
    surfs = torch.stack([torch.as_tensor(it[0]["surface"]) for it in items]).to(device)
    tiers = torch.stack([torch.as_tensor(it[0]["tier"]) for it in items]).to(device)
    pads = torch.stack([torch.as_tensor(it[0]["pad_mask"]) for it in items]).to(device)
    ranks = np.array([it[1] for it in items])
    slams = np.array([it[2] for it in items])
    log.info("probe set: %d players (top5 rate %.3f, slam rate %.4f)",
             len(items), float((ranks <= 5).mean()),
             float((slams >= 1).mean()))
    return nums, surfs, tiers, pads, ranks, slams


@torch.no_grad()
def probe_auc(model: EraModelV6, pack, device: str) -> dict:
    """冻结 state（era=None，下游 arch=v6 形态）+ LR 3-fold AUC。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    nums, surfs, tiers, pads, ranks, slams = pack
    model.eval()
    outs = []
    for i in range(0, len(nums), 512):
        o = model(nums[i: i + 512], surfs[i: i + 512], tiers[i: i + 512],
                  pad_mask=pads[i: i + 512])
        outs.append(o["state"].float().cpu().numpy())
    X = np.concatenate(outs)
    res = {}
    targets = {f"top{T}": (ranks <= T).astype(int) for T in (5, 10, 20)}
    targets["slam"] = (slams >= 1).astype(int)
    for name, y in targets.items():
        if y.sum() < 10:
            res[name] = float("nan")
            continue
        oof = np.zeros(len(y))
        skf = StratifiedKFold(3, shuffle=True, random_state=0)
        for tr, te in skf.split(X, y):
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=2000))
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        res[name] = float(roc_auc_score(y, oof))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pretrain_v29_eradyn_hoxp_s42.yaml")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / args.config).read_text(encoding="utf-8"))
    run_name = cfg["run_name"]
    torch.manual_seed(cfg["optim"]["seed"])
    np.random.seed(cfg["optim"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    jcfg = cfg["jepa"]
    jepa_w = float(jcfg.get("loss_weight", 1.0))
    nce_w = float(jcfg.get("nce_weight", 0.01))
    nce_tau = float(jcfg.get("nce_tau", 0.05))
    dmin, dmax = jcfg["delta_min"], jcfg["delta_max"]
    eval_deltas = jcfg.get("eval_deltas", [20, 60, 90, 120])
    ecfg = cfg.get("era", {})
    era_w = float(ecfg.get("loss_weight", 0.3))
    era_mask_ratio = float(ecfg.get("mask_ratio", 0.3))
    era_drop_p = float(ecfg.get("drop_p", 0.25))
    ws = cfg["data"]["window_size"]
    ds_tr = EraPairDataset("train", ws, dmin=dmin, dmax=dmax)
    ds_va = {d: EraPairDataset("val", ws, fixed_delta=d) for d in eval_deltas}
    if args.smoke:
        ds_tr.anchors = ds_tr.anchors[:2000]
        ds_tr._targets = ds_tr._targets[:2000]
        for d in ds_va:
            ds_va[d].anchors = ds_va[d].anchors[:200]
            ds_va[d]._targets = ds_va[d]._targets[:200]
        cfg["optim"]["epochs"] = 2

    dl_tr = DataLoader(ds_tr, batch_size=cfg["optim"]["batch_size"], shuffle=True,
                       collate_fn=collate_era, num_workers=0)
    dl_va = {d: DataLoader(v, batch_size=cfg["optim"]["batch_size"], shuffle=False,
                           collate_fn=collate_era) for d, v in ds_va.items()}

    online = build_model_era(cfg, device)
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    predictor = EraModPredictor(DYN_DIM).to(device)

    use_mask = cfg.get("tasks", {}).get("mask_recon", {}).get("enabled", False)
    mask_ratio = cfg.get("tasks", {}).get("mask_recon", {}).get("mask_ratio", 0.15)
    mask_w = cfg.get("tasks", {}).get("mask_recon", {}).get("loss_weight", 1.0)
    log.info("v29-eradyn | K=%d era_w=%.2f mask=%.2f drop=%.2f | delta %d-%d",
             K_ERA, era_w, era_mask_ratio, era_drop_p, dmin, dmax)

    params = list(online.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["optim"]["lr"],
                            weight_decay=cfg["optim"]["weight_decay"])
    total_epochs = cfg["optim"]["epochs"]
    steps_per_epoch = len(dl_tr)
    total_steps = total_epochs * steps_per_epoch
    warmup = cfg["optim"]["warmup_steps"]

    def lr_at(step):
        if step < warmup:
            return cfg["optim"]["lr"] * step / max(warmup, 1)
        t = (step - warmup) / max(total_steps - warmup, 1)
        return cfg["optim"]["lr"] * 0.5 * (1 + math.cos(math.pi * t))

    ema_s, ema_e = jcfg["ema_start"], jcfg["ema_end"]
    bf16 = cfg["optim"].get("bf16", True)
    best_val = float("inf")
    ckpt_path = RESULTS_DIR / "checkpoints" / f"{run_name}_best.pt"
    if ckpt_path.exists():
        try:
            old = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            old_ep = old.get("epoch", "unknown")
        except Exception:
            old_ep = "unknown"
        backup = RESULTS_DIR / "checkpoints" / f"{run_name}_best_prev_ep{old_ep}.pt"
        ckpt_path.rename(backup)
        log.info("existing best archived -> %s", backup)
    history = []
    probe_pack = build_probe_set(ds_tr, device) if not args.smoke else None

    def ema_momentum(ep_frac):
        return ema_s + (ema_e - ema_s) * ep_frac

    for ep in range(1, total_epochs + 1):
        t0 = time.time()
        online.train(); predictor.train()
        tr_loss = tr_mask = tr_nce = tr_era = 0.0
        nb = 0
        for step, (cur, tgt, deltas, era_c, era_t) in enumerate(dl_tr):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * steps_per_epoch - steps_per_epoch + step)
            deltas = deltas.to(device)
            era_c = era_c.to(device)
            B = era_c.shape[0]
            grp_drop = torch.rand(B, device=device) < era_drop_p
            em = (torch.rand(B, K_ERA, device=device) < era_mask_ratio) | \
                grp_drop.unsqueeze(-1)
            with torch.amp.autocast("cuda", enabled=bf16, dtype=torch.bfloat16):
                out_o = online(
                    cur["numeric"].to(device), cur["surface"].to(device),
                    cur["tier"].to(device), era=era_c, era_mask=em,
                    pad_mask=cur["pad_mask"].to(device))
                with torch.no_grad():
                    out_t = target(
                        tgt["numeric"].to(device), tgt["surface"].to(device),
                        tgt["tier"].to(device), era=era_t.to(device),
                        pad_mask=tgt["pad_mask"].to(device))
                so = out_o["state"][:, -DYN_DIM:]
                st = out_t["state"][:, -DYN_DIM:]
                pred = predictor(so, deltas, era_c)
                l_pair = pair_loss_dyn(pred, st.detach())
                l_nce = temporal_nce(pred, st.detach(), so.detach(), nce_tau)
                loss = jepa_w * l_pair + nce_w * l_nce
                if use_mask:
                    num = cur["numeric"].to(device)
                    mr = torch.rand(B, num.shape[1], device=device) < mask_ratio
                    out_m = online(num, cur["surface"].to(device),
                                   cur["tier"].to(device), era=era_c, era_mask=em,
                                   masked_positions=mr,
                                   pad_mask=cur["pad_mask"].to(device))
                    valid = ~cur["nan_mask"].to(device)
                    l_mask = F.smooth_l1_loss(
                        out_m["recon"][valid], num[valid])
                    loss = loss + mask_w * l_mask
                    tr_mask += float(l_mask)
                if em.any():
                    l_era = F.smooth_l1_loss(out_o["era_recon"][em], era_c[em])
                    loss = loss + era_w * l_era
                    tr_era += float(l_era)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            m = ema_momentum(ep / total_epochs)
            with torch.no_grad():
                for pt, po in zip(target.parameters(), online.parameters()):
                    pt.mul_(m).add_(po.detach(), alpha=1 - m)
                for bt, bo in zip(target.buffers(), online.buffers()):
                    bt.copy_(bo)
            tr_loss += float(loss.detach()); tr_nce += float(l_nce); nb += 1
        online.eval(); predictor.eval()
        va = {}
        with torch.no_grad():
            for d, dl in dl_va.items():
                s, nv = 0.0, 0
                for cur, tgt, deltas, era_c, era_t in dl:
                    era_cd = era_c.to(device)
                    out_o = online(
                        cur["numeric"].to(device), cur["surface"].to(device),
                        cur["tier"].to(device), era=era_cd,
                        pad_mask=cur["pad_mask"].to(device))
                    out_t = target(
                        tgt["numeric"].to(device), tgt["surface"].to(device),
                        tgt["tier"].to(device), era=era_t.to(device),
                        pad_mask=tgt["pad_mask"].to(device))
                    pred = predictor(out_o["state"][:, -DYN_DIM:],
                                     deltas.to(device), era_cd)
                    s += float(pair_loss_dyn(pred,
                                             out_t["state"][:, -DYN_DIM:]))
                    nv += 1
                va[d] = s / max(nv, 1)
        tr_l = tr_loss / max(nb, 1)
        va_in = float(np.mean([va[d] for d in eval_deltas if d <= dmax]))
        va_out = float(np.mean([va[d] for d in eval_deltas if d > dmax])) if any(
            d > dmax for d in eval_deltas) else float("nan")
        pr = probe_auc(online, probe_pack, device) if probe_pack else {}
        log.info("epoch %d/%d | train %.4f mask %.4f nce %.4f era %.4f | "
                 "val(in) %.5f val(out) %.5f | probe5 %.4f probe10 %.4f "
                 "probe20 %.4f slam %.4f | %s | %ds",
                 ep, total_epochs, tr_l, tr_mask / max(nb, 1),
                 tr_nce / max(nb, 1), tr_era / max(nb, 1), va_in, va_out,
                 pr.get("top5", float("nan")), pr.get("top10", float("nan")),
                 pr.get("top20", float("nan")), pr.get("slam", float("nan")),
                 {d: round(v, 5) for d, v in va.items()},
                 int(time.time() - t0))
        history.append({"epoch": ep, "train": tr_l, "nce": tr_nce / max(nb, 1),
                        "era": tr_era / max(nb, 1),
                        "val_in": va_in, "val_out": va_out, "probe": pr,
                        "val_by_delta": {str(d): v for d, v in va.items()}})
        if va_in < best_val:
            best_val = va_in
            cfg_v6 = copy.deepcopy(cfg)
            cfg_v6["model"]["arch"] = "v6"
            torch.save({"model": online.state_dict(), "cfg": cfg_v6,
                        "epoch": ep,
                        "val": {"jepa_in": va_in, "jepa_out": va_out},
                        "target": target.state_dict(),
                        "predictor": predictor.state_dict()},
                       ckpt_path)
    cfg_v6 = copy.deepcopy(cfg)
    cfg_v6["model"]["arch"] = "v6"
    last_path = RESULTS_DIR / "checkpoints" / f"{run_name}_last.pt"
    torch.save({"model": online.state_dict(), "cfg": cfg_v6,
                "epoch": total_epochs,
                "val": {"jepa_in": va_in, "jepa_out": va_out},
                "target": target.state_dict(),
                "predictor": predictor.state_dict()},
               last_path)
    (RESULTS_DIR / "tables" / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history, "best_val": best_val}, indent=1))
    log.info("best val(in): %.5f | checkpoint -> %s", best_val, ckpt_path)


if __name__ == "__main__":
    main()
