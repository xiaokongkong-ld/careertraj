"""CareerTraj v28-gnn2：v27 自我图 + 漂移修复 + 图辅助损失 + 探针早停。

相对 v27 的三处变更（针对 v27 暴露的两个缺陷）：

1. 邻居编码漂移修复：v27 用 EMA target 编码邻居，target 每步更新，
   GAT 输入分布持续漂移，动力学 val(in) 从 epoch 6 起发散。
   v28 引入独立的 ctx_net（online.base 的副本），只在每个 epoch 结束时
   从 target 同步一次——漂移降到 epoch 级。

2. 图辅助损失（锚住 state）：主角 state 经小 MLP 重建邻居状态的均值，
   权重 0.3。让邻居信息在 state 中显式可读，而不是只靠 GAT 选择性吸收。

3. 内置线性探针早停：每 epoch 在 train 内部子集（前 50 场窗口，
   best_rank<=5/20 标签，LR 3-fold）测表征质量；连续 5 轮不提升即停，
   checkpoint 按探针最优保存（不用评估集，无泄漏）。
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

from .paths import PROCESSED_DIR, PROJECT_ROOT, RESULTS_DIR
from .pretrain_v14 import temporal_nce
from .pretrain_v15 import DYN_DIM, pair_loss_dyn
from .pretrain_v18 import DualClockPredictor
from .pretrain_v27_gnn import (CTX_LEN, K_CTX, EgoGraphDataset, GNNModelV6,
                               build_model_gnn, collate_gnn, encode_ctx,
                               export_state_dict)

log = logging.getLogger(__name__)

PATIENCE = 5          # 探针连续不提升轮数
PROBE_MIN_EP = 8      # 之前不早停
PROBE_N = 1500        # 探针子集人数
CTX_AUX_W = 0.3


class CtxAuxHead(nn.Module):
    """state -> 邻居状态均值（图辅助重建头）。"""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):
        return self.net(x)


def build_probe_set(ds: EgoGraphDataset, device: str, n: int = PROBE_N):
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
    pids = [p for p in ds.base._by_player.keys() if p in lab.index]
    rng.shuffle(pids)
    for pid in pids:
        g = ds.base._by_player[pid]
        if len(g) < 55:
            continue
        br = lab.loc[pid, "best_rank"]
        if not np.isfinite(br):
            continue
        it = ds._slice(pid, 50)
        items.append((it, int(br), int(slam.get(pid, 0))))
        if len(items) >= n:
            break
    nums = torch.stack([it[0]["numeric"] for it in items]).to(device)
    surfs = torch.stack([it[0]["surface"] for it in items]).to(device)
    tiers = torch.stack([it[0]["tier"] for it in items]).to(device)
    pads = torch.stack([it[0]["pad_mask"] for it in items]).to(device)
    ranks = np.array([it[1] for it in items])
    slams = np.array([it[2] for it in items])
    log.info("probe set: %d players (top5 rate %.3f, slam rate %.4f)",
             len(items), float((ranks <= 5).mean()),
             float((slams >= 1).mean()))
    return nums, surfs, tiers, pads, ranks, slams


@torch.no_grad()
def probe_auc(model: GNNModelV6, pack, device: str) -> dict:
    """冻结 state + LR 3-fold AUC（top5/10/20 + 大满贯）。"""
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
    ap.add_argument("--config", default="pretrain_v28_gnn2_hoxp_s42.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="从 run_name_resume.pt 续训（含优化器与早停状态）")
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
    graph_drop_p = float(cfg.get("graph", {}).get("drop_p", 0.25))
    ws = cfg["data"]["window_size"]
    ds_tr = EgoGraphDataset("train", ws, dmin=dmin, dmax=dmax)
    ds_va = {d: EgoGraphDataset("val", ws, fixed_delta=d) for d in eval_deltas}
    if args.smoke:
        ds_tr.anchors = ds_tr.anchors[:2000]
        ds_tr._targets = ds_tr._targets[:2000]
        for d in ds_va:
            ds_va[d].anchors = ds_va[d].anchors[:200]
            ds_va[d]._targets = ds_va[d]._targets[:200]
        cfg["optim"]["epochs"] = 2

    dl_tr = DataLoader(ds_tr, batch_size=cfg["optim"]["batch_size"], shuffle=True,
                       collate_fn=collate_gnn, num_workers=0)
    dl_va = {d: DataLoader(v, batch_size=cfg["optim"]["batch_size"], shuffle=False,
                           collate_fn=collate_gnn) for d, v in ds_va.items()}

    online = build_model_gnn(cfg, device)
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    # 慢速邻居编码器：每 epoch 末从 target 同步一次
    ctx_net = copy.deepcopy(online.base)
    for p in ctx_net.parameters():
        p.requires_grad_(False)
    aux_head = CtxAuxHead(cfg["model"]["d_model"]).to(device)
    predictor = DualClockPredictor(DYN_DIM).to(device)

    use_mask = cfg.get("tasks", {}).get("mask_recon", {}).get("enabled", False)
    mask_ratio = cfg.get("tasks", {}).get("mask_recon", {}).get("mask_ratio", 0.15)
    mask_w = cfg.get("tasks", {}).get("mask_recon", {}).get("loss_weight", 1.0)
    log.info("v28-gnn2 | K=%d ctx_len=%d drop=%.2f aux_w=%.2f | probe every ep",
             K_CTX, CTX_LEN, graph_drop_p, CTX_AUX_W)

    params = (list(online.parameters()) + list(predictor.parameters())
              + list(aux_head.parameters()))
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
    ckpt_path = RESULTS_DIR / "checkpoints" / f"{run_name}_best.pt"
    probe_pack = build_probe_set(ds_tr, device) if not args.smoke else None
    history = []
    best_probe = -1.0
    bad_epochs = 0
    start_ep = 0
    if args.resume:
        rpath = RESULTS_DIR / "checkpoints" / f"{run_name}_resume.pt"
        r = torch.load(rpath, map_location=device, weights_only=False)
        online.load_state_dict(r["model"])
        target.load_state_dict(r["target"])
        predictor.load_state_dict(r["predictor"])
        aux_head.load_state_dict(r["aux_head"])
        opt.load_state_dict(r["opt"])
        best_probe = r["best_probe"]
        bad_epochs = r["bad_epochs"]
        history = r["history"]
        start_ep = r["epoch"]
        torch.set_rng_state(r["rng_torch"].cpu())
        if r.get("rng_cuda"):
            torch.cuda.set_rng_state_all(
                [s.cpu() for s in r["rng_cuda"]])
        np.random.set_state(r["rng_np"])
        # ctx_net 从 target 重新同步（与 epoch 末状态一致）
        with torch.no_grad():
            for pc, pt in zip(ctx_net.parameters(), target.base.parameters()):
                pc.copy_(pt)
            for bc, bt in zip(ctx_net.buffers(), target.base.buffers()):
                bc.copy_(bt)
        log.info("resumed from epoch %d (best probe %.4f)",
                 start_ep, best_probe)

    def ema_momentum(ep_frac):
        return ema_s + (ema_e - ema_s) * ep_frac

    def encode_ctx_slow(ctx_dict):
        B, K = ctx_dict["numeric"].shape[:2]
        num = ctx_dict["numeric"].to(device).view(B * K, CTX_LEN, -1)
        with torch.no_grad():
            o = ctx_net(num, ctx_dict["surface"].to(device).view(B * K, -1),
                        ctx_dict["tier"].to(device).view(B * K, -1),
                        pad_mask=ctx_dict["pad_mask"].to(device).view(B * K, -1))
        return o["state"].view(B, K, -1)

    def make_ctx(ctx_dict, keep_graph: bool):
        if not keep_graph:
            return None, None, None
        st = encode_ctx_slow(ctx_dict)
        key_pad = ctx_dict["pad_mask"].all(dim=-1).to(device)
        all_empty = key_pad.all(dim=-1)
        if bool(all_empty.any()):
            key_pad[all_empty, 0] = False
        return st, ctx_dict["edge_type"].to(device), key_pad

    stop_early = False
    for ep in range(start_ep + 1, total_epochs + 1):
        t0 = time.time()
        online.train(); predictor.train(); aux_head.train()
        tr_loss = tr_mask = tr_nce = tr_aux = 0.0
        nb = 0
        for step, (cur, tgt, deltas, ctx_c, ctx_t) in enumerate(dl_tr):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * steps_per_epoch - steps_per_epoch + step)
            deltas = deltas.to(device)
            keep = float(torch.rand(1).item()) > graph_drop_p
            with torch.amp.autocast("cuda", enabled=bf16, dtype=torch.bfloat16):
                cs_c, ce_c, cp_c = make_ctx(ctx_c, keep)
                out_o = online(
                    cur["numeric"].to(device), cur["surface"].to(device),
                    cur["tier"].to(device), pad_mask=cur["pad_mask"].to(device),
                    ctx_states=cs_c, ctx_edge=ce_c, ctx_pad=cp_c)
                with torch.no_grad():
                    cs_t = encode_ctx_slow(ctx_t) if keep else None
                    out_t = target(
                        tgt["numeric"].to(device), tgt["surface"].to(device),
                        tgt["tier"].to(device),
                        pad_mask=tgt["pad_mask"].to(device),
                        ctx_states=cs_t,
                        ctx_edge=ctx_t["edge_type"].to(device) if keep else None,
                        ctx_pad=ctx_t["pad_mask"].all(dim=-1).to(device)
                        if keep else None)
                so = out_o["state"][:, -DYN_DIM:]
                st = out_t["state"][:, -DYN_DIM:]
                pred = predictor(so, deltas)
                l_pair = pair_loss_dyn(pred, st.detach())
                l_nce = temporal_nce(pred, st.detach(), so.detach(), nce_tau)
                loss = jepa_w * l_pair + nce_w * l_nce
                if use_mask:
                    num = cur["numeric"].to(device)
                    mr = torch.rand(B := deltas.shape[0], num.shape[1],
                                    device=device) < mask_ratio
                    out_m = online(num, cur["surface"].to(device),
                                   cur["tier"].to(device), masked_positions=mr,
                                   pad_mask=cur["pad_mask"].to(device),
                                   ctx_states=cs_c, ctx_edge=ce_c, ctx_pad=cp_c)
                    valid = ~cur["nan_mask"].to(device)
                    l_mask = F.smooth_l1_loss(
                        out_m["recon"][valid], num[valid])
                    loss = loss + mask_w * l_mask
                    tr_mask += float(l_mask)
                if keep:
                    # 图辅助：state 重建邻居状态均值（无图 batch 跳过）
                    ctx_mean = cs_c.mean(dim=1)
                    l_aux = F.smooth_l1_loss(
                        aux_head(out_o["state"]), ctx_mean.detach())
                    loss = loss + CTX_AUX_W * l_aux
                    tr_aux += float(l_aux)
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
        # epoch 末：慢速邻居编码器从 target 同步（漂移 -> epoch 级）
        with torch.no_grad():
            for pc, pt in zip(ctx_net.parameters(), target.base.parameters()):
                pc.copy_(pt)
            for bc, bt in zip(ctx_net.buffers(), target.base.buffers()):
                bc.copy_(bt)
        # ---- val ----
        online.eval(); predictor.eval()
        va = {}
        with torch.no_grad():
            for d, dl in dl_va.items():
                s, nv = 0.0, 0
                for cur, tgt, deltas, ctx_c, ctx_t in dl:
                    cs_c, ce_c, cp_c = make_ctx(ctx_c, True)
                    cs_t, ce_t, cp_t = make_ctx(ctx_t, True)
                    out_o = online(
                        cur["numeric"].to(device), cur["surface"].to(device),
                        cur["tier"].to(device),
                        pad_mask=cur["pad_mask"].to(device),
                        ctx_states=cs_c, ctx_edge=ce_c, ctx_pad=cp_c)
                    out_t = target(
                        tgt["numeric"].to(device), tgt["surface"].to(device),
                        tgt["tier"].to(device),
                        pad_mask=tgt["pad_mask"].to(device),
                        ctx_states=cs_t, ctx_edge=ce_t, ctx_pad=cp_t)
                    pred = predictor(out_o["state"][:, -DYN_DIM:],
                                     deltas.to(device))
                    s += float(pair_loss_dyn(pred,
                                             out_t["state"][:, -DYN_DIM:]))
                    nv += 1
                va[d] = s / max(nv, 1)
        tr_l = tr_loss / max(nb, 1)
        va_in = float(np.mean([va[d] for d in eval_deltas if d <= dmax]))
        va_out = float(np.mean([va[d] for d in eval_deltas if d > dmax])) if any(
            d > dmax for d in eval_deltas) else float("nan")
        # ---- 探针 ----
        pr = probe_auc(online, probe_pack, device) if probe_pack else {}
        probe_score = pr.get("top5", float("nan"))
        improved = probe_score > best_probe
        if improved:
            best_probe = probe_score
            bad_epochs = 0
            cfg_v6 = copy.deepcopy(cfg)
            cfg_v6["model"]["arch"] = "v6"
            torch.save({"model": export_state_dict(online), "cfg": cfg_v6,
                        "epoch": ep, "probe": pr,
                        "val": {"jepa_in": va_in, "jepa_out": va_out},
                        "target": export_state_dict(target),
                        "predictor": predictor.state_dict()},
                       ckpt_path)
        else:
            bad_epochs += 1
        log.info("epoch %d/%d | train %.4f mask %.4f nce %.4f aux %.4f | "
                 "val(in) %.5f | probe5 %.4f probe10 %.4f probe20 %.4f "
                 "slam %.4f %s | bad %d | %ds",
                 ep, total_epochs, tr_l, tr_mask / max(nb, 1),
                 tr_nce / max(nb, 1), tr_aux / max(nb, 1), va_in,
                 pr.get("top5", float("nan")), pr.get("top10", float("nan")),
                 pr.get("top20", float("nan")), pr.get("slam", float("nan")),
                 "*" if improved else "", bad_epochs, int(time.time() - t0))
        history.append({"epoch": ep, "train": tr_l, "val_in": va_in,
                        "val_out": va_out, "probe": pr,
                        "val_by_delta": {str(d): v for d, v in va.items()}})
        # 每 epoch 保存续训快照（含优化器/RNG/早停状态）
        torch.save({"epoch": ep, "model": online.state_dict(),
                    "target": target.state_dict(),
                    "predictor": predictor.state_dict(),
                    "aux_head": aux_head.state_dict(),
                    "opt": opt.state_dict(),
                    "best_probe": best_probe, "bad_epochs": bad_epochs,
                    "history": history,
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda": (torch.cuda.get_rng_state_all()
                                 if device == "cuda" else None),
                    "rng_np": np.random.get_state()},
                   RESULTS_DIR / "checkpoints" / f"{run_name}_resume.pt")
        if ep >= PROBE_MIN_EP and bad_epochs >= PATIENCE:
            log.info("early stop: probe no improve for %d epochs", PATIENCE)
            stop_early = True
            break
    cfg_v6 = copy.deepcopy(cfg)
    cfg_v6["model"]["arch"] = "v6"
    last_path = RESULTS_DIR / "checkpoints" / f"{run_name}_last.pt"
    torch.save({"model": export_state_dict(online), "cfg": cfg_v6,
                "epoch": ep, "val": {"jepa_in": va_in, "jepa_out": va_out},
                "target": export_state_dict(target),
                "predictor": predictor.state_dict()},
               last_path)
    (RESULTS_DIR / "tables" / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history, "best_probe": best_probe,
                    "stopped_early": stop_early, "epochs": ep}, indent=1))
    log.info("best probe5: %.4f | epochs: %d | ckpt -> %s",
             best_probe, ep, ckpt_path)


if __name__ == "__main__":
    main()
