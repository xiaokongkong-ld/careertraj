"""CareerTraj v27-gnn：自我图注意力条件化（ego-graph attention conditioning）。

动机：球员轨迹不只由自己的比赛序列决定，还由所处的竞争网络决定——
"很强但生在三巨头时代"是结构性现象，需要显式建模同时代球员。

架构（两尺度）：
- 尺度 1：v6 主干编码主角 60 场窗口（不变）；
- 尺度 2：以自我图条件化——K 个邻居（8 个最近交手对手 + 4 个当时
  同 tour Elo top-4），各取当时最近 20 场，用 EMA target 编码器
  no_grad 编码为状态；GAT 层以主角 CLS 为 query、邻居状态为 kv：
      state' = state + GAT(state, kv = 邻居状态 + 边类型嵌入)
- 目标不变：掩码重建 + 双时钟动力学；25% 概率整组丢弃邻居图
  （保证下游 arch=v6 加载时状态可用）。

无泄漏：邻居名单与窗口只用 <= 窗口结束日期的信息。
ckpt 存 arch=v6，下游 strict=False 忽略 gat_* / edge_emb 参数。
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
from .pretrain_v11 import build_model as _build_v6
from .pretrain_v14 import temporal_nce
from .pretrain_v15 import DYN_DIM, pair_loss_dyn
from .pretrain_v18 import DualClockPairDataset, DualClockPredictor

log = logging.getLogger(__name__)

K_OPP = 8            # 最近交手对手数
K_TOP = 4            # 时代 top 球员数
K_CTX = K_OPP + K_TOP
CTX_LEN = 20         # 邻居窗口长度（场）
ERA_TOPK_PARQUET = PROCESSED_DIR / "era_topk.parquet"


class EraTopK:
    """tour x month_end -> rank<=K_TOP 球员名单（无泄漏查询）。"""

    def __init__(self):
        snap = pd.read_parquet(ERA_TOPK_PARQUET)
        snap["month_end"] = pd.to_datetime(snap["month_end"])
        self._by_tour: dict[str, dict] = {}
        for tour, g in snap.groupby("tour"):
            g = g.sort_values(["month_end", "rank"])
            mes = g["month_end"].drop_duplicates().to_numpy()
            tops = {me: gg["player_id"].tolist() for me, gg in g.groupby("month_end")}
            self._by_tour[str(tour)] = (mes, tops)

    def lookup(self, tour: str, date: pd.Timestamp, exclude: set[str]) -> list[str]:
        got = self._by_tour.get(str(tour))
        if got is None:
            return []
        mes, tops = got
        i = int(np.searchsorted(mes, np.datetime64(date), side="right")) - 1
        if i < 0:
            return []
        ids = [p for p in tops[mes[i]] if p not in exclude]
        return ids[:K_TOP]


class EgoGraphDataset(DualClockPairDataset):
    """DualClockPairDataset + 每个 anchor/target 的自我图邻居窗口。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.topk = EraTopK()
        self._tour = {pid: str(g["tour"].iloc[0])
                      for pid, g in self._by_player.items()}
        # pid -> (dates_np, ends_np)：按日期定位窗口
        self._date_idx = {}
        for pid, g in self._by_player.items():
            gg = g.sort_values("date")
            self._date_idx[pid] = (
                gg["date"].to_numpy(),
                gg["career_match_no"].to_numpy())

    def _end_before(self, pid: str, date) -> int | None:
        """球员 pid 在 date 之前最后一场的 career_match_no。"""
        got = self._date_idx.get(pid)
        if got is None:
            return None
        dates, ends = got
        i = int(np.searchsorted(dates, np.datetime64(date), side="right")) - 1
        return int(ends[i]) if i >= 0 else None

    def _slice_len(self, pid: str, end: int, length: int) -> dict:
        """定长切片（左 padding），供邻居窗口用。"""
        g = self._by_player[pid]
        seq = g.loc[:end].tail(length)
        chans = self.base.chans
        num = seq[chans].to_numpy(dtype="float32")
        nan_mask = np.isnan(num)
        num = np.where(nan_mask, 0.0, num)
        surf = seq["surface_idx"].to_numpy(dtype="int64")
        tier = seq["tier_idx"].to_numpy(dtype="int64")
        n = len(seq)
        if n < length:
            p = length - n
            num = np.vstack([np.zeros((p, num.shape[1]), dtype="float32"), num])
            nan_mask = np.vstack([np.ones((p, nan_mask.shape[1]), bool), nan_mask])
            surf = np.concatenate([np.zeros(p, dtype="int64"), surf])
            tier = np.concatenate([np.zeros(p, dtype="int64"), tier])
            pad_mask = np.concatenate([np.ones(p, bool), np.zeros(n, bool)])
        else:
            pad_mask = np.zeros(length, dtype=bool)
        return {"numeric": torch.from_numpy(num.copy()),
                "nan_mask": torch.from_numpy(nan_mask.copy()),
                "surface": torch.from_numpy(surf.copy()),
                "tier": torch.from_numpy(tier.copy()),
                "pad_mask": torch.from_numpy(pad_mask.copy())}

    def _neighbors(self, pid: str, end: int) -> list[tuple[str, int, int]]:
        """返回 [(pid, end, edge_type), ...]：8 个最近对手 + 4 个时代 top。"""
        g = self._by_player[pid]
        seq = g.loc[:end].tail(K_OPP)
        d = seq["date"].iloc[-1]
        out: list[tuple[str, int, int]] = []
        seen = {pid}
        for opp in reversed(seq["opp_id"].astype(str).tolist()):  # 从最近往前
            if opp in seen or len([o for o in out if o[2] == 0]) >= K_OPP:
                continue
            oe = self._end_before(opp, d)
            if oe is not None:
                out.append((opp, oe, 0))
                seen.add(opp)
        tour = self._tour[pid]
        for tp in self.topk.lookup(tour, d, seen):
            te = self._end_before(tp, d)
            if te is not None:
                out.append((tp, te, 1))
                seen.add(tp)
        return out

    def _ctx_pack(self, nbrs: list[tuple[str, int, int]]) -> dict:
        """邻居窗口打包成 [K_CTX, ...] 张量（缺失位 pad_mask=True）。"""
        items = [self._slice_len(p, e, CTX_LEN) for p, e, _ in nbrs]
        etypes = [t for _, _, t in nbrs]
        while len(items) < K_CTX:  # 生涯早期邻居不足时补空位
            items.append(None)
            etypes.append(0)
        num, nan, sf, tr, pm_ = [], [], [], [], []
        for it in items:
            if it is None:
                num.append(torch.zeros(CTX_LEN, len(self.base.chans)))
                nan.append(torch.ones(CTX_LEN, len(self.base.chans), dtype=torch.bool))
                sf.append(torch.zeros(CTX_LEN, dtype=torch.int64))
                tr.append(torch.zeros(CTX_LEN, dtype=torch.int64))
                pm_.append(torch.ones(CTX_LEN, dtype=torch.bool))
            else:
                num.append(it["numeric"]); nan.append(it["nan_mask"])
                sf.append(it["surface"]); tr.append(it["tier"])
                pm_.append(it["pad_mask"])
        return {"numeric": torch.stack(num), "nan_mask": torch.stack(nan),
                "surface": torch.stack(sf), "tier": torch.stack(tr),
                "pad_mask": torch.stack(pm_),
                "edge_type": torch.tensor(etypes, dtype=torch.int64),
                "n_real": len(nbrs)}

    def __getitem__(self, i: int):
        pid, e = self.anchors[i]
        ends, _ = self._targets[i]
        if self.fixed_delta is not None:
            d = self.fixed_delta
        else:
            d = int(ends[np.random.randint(len(ends))]) - e
        dd = int((self._date_at(pid, e + d) - self._date_at(pid, e)).days)
        ctx_cur = self._ctx_pack(self._neighbors(pid, e))
        ctx_tgt = self._ctx_pack(self._neighbors(pid, e + d))
        return (self._slice(pid, e), self._slice(pid, e + d), (d, dd),
                ctx_cur, ctx_tgt)


def collate_gnn(batch):
    from .pretrain_v18 import collate_dual
    cur, tgt, deltas = collate_dual([(b[0], b[1], b[2]) for b in batch])

    def stack_ctx(key):
        return {k: torch.stack([b[key][k] for b in batch])
                for k in ("numeric", "nan_mask", "surface", "tier", "pad_mask",
                          "edge_type")}

    return cur, tgt, deltas, stack_ctx(3), stack_ctx(4)


class GATLayer(nn.Module):
    """主角 CLS 为 query、邻居状态为 key/value 的单层多头图注意力。"""

    def __init__(self, d: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                          batch_first=True)
        self.edge_emb = nn.Embedding(2, d)
        self.ffn = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * d, d))
        self.ln2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q_state: torch.Tensor, ctx: torch.Tensor,
                edge_type: torch.Tensor, key_pad: torch.Tensor) -> torch.Tensor:
        # q_state [B, D]；ctx [B, K, D]；edge_type [B, K]；key_pad [B, K]（True=空位）
        kv = self.ln_kv(ctx + self.edge_emb(edge_type).to(ctx.dtype))
        q = self.ln_q(q_state).unsqueeze(1)
        o, _ = self.attn(q, kv, kv, key_padding_mask=key_pad,
                         need_weights=False)
        x = q_state + self.drop(o.squeeze(1))
        return x + self.drop(self.ffn(self.ln2(x)))


class GNNModelV6(nn.Module):
    """v6 主干 + 顶部 GAT 图条件化。ctx=None 时退化为普通 v6。"""

    def __init__(self, base: nn.Module, n_ctx: int = K_CTX, n_heads: int = 8):
        super().__init__()
        self.base = base
        self.gat = GATLayer(base.d_model, n_heads, dropout=0.1)
        self.n_ctx = n_ctx
        # 兼容属性（embed.py / EMA 需要）
        self.d_model = base.d_model

    def forward(self, numeric, surface, tier, masked_positions=None,
                pad_mask=None, ctx_states=None, ctx_edge=None, ctx_pad=None):
        out = self.base(numeric, surface, tier,
                        masked_positions=masked_positions, pad_mask=pad_mask)
        if ctx_states is not None:
            out["state"] = self.gat(out["state"], ctx_states,
                                    ctx_edge, ctx_pad)
        return out


def export_state_dict(model: GNNModelV6) -> dict:
    """剥掉 base. 前缀存 ckpt：下游普通 v6 + strict=False 直接兼容。"""
    return {(k[5:] if k.startswith("base.") else k): v
            for k, v in model.state_dict().items()}


def build_model_gnn(cfg: dict, device: str) -> GNNModelV6:
    base = _build_v6(cfg, "cpu")
    return GNNModelV6(base, n_ctx=K_CTX, n_heads=cfg["model"]["n_heads"]).to(device)


def encode_ctx(target: nn.Module, ctx: dict, device: str) -> torch.Tensor:
    """EMA target 编码邻居窗口（no_grad）：[B, K, D]。"""
    B, K = ctx["numeric"].shape[:2]
    num = ctx["numeric"].to(device).view(B * K, CTX_LEN, -1)
    with torch.no_grad():
        out = target.base(num, ctx["surface"].to(device).view(B * K, -1),
                            ctx["tier"].to(device).view(B * K, -1),
                            pad_mask=ctx["pad_mask"].to(device).view(B * K, -1))
    return out["state"].view(B, K, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pretrain_v27_gnn_hoxp_s42.yaml")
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
    gcfg = cfg.get("graph", {})
    graph_drop_p = float(gcfg.get("drop_p", 0.25))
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
    predictor = DualClockPredictor(DYN_DIM).to(device)

    use_mask = cfg.get("tasks", {}).get("mask_recon", {}).get("enabled", False)
    mask_ratio = cfg.get("tasks", {}).get("mask_recon", {}).get("mask_ratio", 0.15)
    mask_w = cfg.get("tasks", {}).get("mask_recon", {}).get("loss_weight", 1.0)
    log.info("v27-gnn | K=%d (%d opp + %d top) ctx_len=%d drop=%.2f | delta %d-%d",
             K_CTX, K_OPP, K_TOP, CTX_LEN, graph_drop_p, dmin, dmax)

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

    def ema_momentum(ep_frac):
        return ema_s + (ema_e - ema_s) * ep_frac

    def make_ctx(ctx_dict, keep_graph: bool):
        """编码邻居（target，no_grad）；keep_graph=False 时整组弃图。"""
        if not keep_graph:
            return None, None, None
        st = encode_ctx(target, ctx_dict, device)
        key_pad = ctx_dict["pad_mask"].all(dim=-1).to(device)  # [B, K] 空邻居
        all_empty = key_pad.all(dim=-1)
        if bool(all_empty.any()):
            key_pad[all_empty, 0] = False  # 防护：至少保留一个 key
        return st, ctx_dict["edge_type"].to(device), key_pad

    for ep in range(1, total_epochs + 1):
        t0 = time.time()
        online.train(); predictor.train()
        tr_loss = tr_mask = tr_nce = 0.0
        nb = 0
        for step, (cur, tgt, deltas, ctx_c, ctx_t) in enumerate(dl_tr):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * steps_per_epoch - steps_per_epoch + step)
            deltas = deltas.to(device)
            B = deltas.shape[0]
            keep = float(torch.rand(1).item()) > graph_drop_p
            with torch.amp.autocast("cuda", enabled=bf16, dtype=torch.bfloat16):
                cs_c, ce_c, cp_c = make_ctx(ctx_c, keep)
                out_o = online(
                    cur["numeric"].to(device), cur["surface"].to(device),
                    cur["tier"].to(device), pad_mask=cur["pad_mask"].to(device),
                    ctx_states=cs_c, ctx_edge=ce_c, ctx_pad=cp_c)
                with torch.no_grad():
                    cs_t = encode_ctx(target, ctx_t, device) if keep else None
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
                    mr = torch.rand(B, num.shape[1], device=device) < mask_ratio
                    out_m = online(num, cur["surface"].to(device),
                                   cur["tier"].to(device), masked_positions=mr,
                                   pad_mask=cur["pad_mask"].to(device),
                                   ctx_states=cs_c, ctx_edge=ce_c, ctx_pad=cp_c)
                    valid = ~cur["nan_mask"].to(device)
                    l_mask = F.smooth_l1_loss(
                        out_m["recon"][valid], num[valid])
                    loss = loss + mask_w * l_mask
                    tr_mask += float(l_mask)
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
        log.info("epoch %d/%d | train %.4f mask %.4f nce %.4f | "
                 "val(in) %.5f val(out) %.5f | %s | gamma %.2f | %ds",
                 ep, total_epochs, tr_l, tr_mask / max(nb, 1),
                 tr_nce / max(nb, 1), va_in, va_out,
                 {d: round(v, 5) for d, v in va.items()},
                 float(predictor.log_gamma.exp()), int(time.time() - t0))
        history.append({"epoch": ep, "train": tr_l, "nce": tr_nce / max(nb, 1),
                        "val_in": va_in, "val_out": va_out,
                        "val_by_delta": {str(d): v for d, v in va.items()},
                        "gamma": float(predictor.log_gamma.exp())})
        if va_in < best_val:
            best_val = va_in
            cfg_v6 = copy.deepcopy(cfg)
            cfg_v6["model"]["arch"] = "v6"
            torch.save({"model": export_state_dict(online), "cfg": cfg_v6,
                        "epoch": ep,
                        "val": {"jepa_in": va_in, "jepa_out": va_out},
                        "target": export_state_dict(target),
                        "predictor": predictor.state_dict()},
                       ckpt_path)
    cfg_v6 = copy.deepcopy(cfg)
    cfg_v6["model"]["arch"] = "v6"
    last_path = RESULTS_DIR / "checkpoints" / f"{run_name}_last.pt"
    torch.save({"model": export_state_dict(online), "cfg": cfg_v6,
                "epoch": total_epochs,
                "val": {"jepa_in": va_in, "jepa_out": va_out},
                "target": export_state_dict(target),
                "predictor": predictor.state_dict()},
               last_path)
    (RESULTS_DIR / "tables" / f"{run_name}_metrics.json").write_text(
        json.dumps({"history": history, "best_val": best_val}, indent=1))
    log.info("best val(in): %.5f | checkpoint -> %s", best_val, ckpt_path)


if __name__ == "__main__":
    main()
