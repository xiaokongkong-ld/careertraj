"""CareerTraj v26-era：双时钟动力学 + 时代条件 token（era tokens）。

动机：诊断（t1_era_depth）显示冻结嵌入±时代特征在下游无增益——
时代信息可能已被对手通道榨干，也可能"加在输出端"本身无效。
本版把时代信息移到输入端：K=6 个时代 token 与比赛序列一起做注意力，
让主干在编码过程中条件化于时代背景（"生于三巨头时代"的可迁移先验）。

设计（方案 C 最小实现）：
- 时代快照：tour x 月末，540 天活跃窗，预计算 era_snapshots.parquet；
  查询用窗口结束日期之前的最近月末，无泄漏。
- K=6：活跃 Elo 第 1/10/50 名、Elo>=2300 人数、活跃冠军数、
  第 10 名 Elo 的年差分。z-score（用 <=2021 的快照拟合）。
- token_i = v_i * e_i（FT-Transformer 风格），拼在 CLS 之后，recency 不衰减。
- 目标：随机掩码重建 era token（smooth_l1，w=0.3）；25% 样本整组掩码
  （era dropout），保证下游无 era token 时（arch=v6 加载）状态可用。
- 主干、动力学（v18 双时钟）、掩码重建全部不变。
- ckpt 存 arch=v6，下游 strict=False 加载自动忽略 era_* 参数。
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
import yaml
from torch.utils.data import DataLoader

from .model_v6 import CareerTrajModelV6
from .paths import PROCESSED_DIR, PROJECT_ROOT, RESULTS_DIR
from .pretrain_v11 import build_model as _build_v6
from .pretrain_v14 import temporal_nce
from .pretrain_v15 import (DYN_DIM, DampedDriftPredictor, pair_loss_dyn)
from .pretrain_v18 import (DAY_SCALE, DualClockPairDataset,
                           DualClockPredictor, collate_dual)

log = logging.getLogger(__name__)

ERA_COLS = ["era_e1", "era_e10", "era_e50", "era_n2300", "era_champs", "era_de10"]
K_ERA = len(ERA_COLS)
ERA_SNAP_PARQUET = PROCESSED_DIR / "era_snapshots.parquet"
ERA_SCALER_JSON = PROCESSED_DIR / "era_scaler.json"


class EraSnapshot:
    """tour x month_end 时代快照查询（无泄漏：只用 <= date 的最近月末）。"""

    def __init__(self):
        snap = pd.read_parquet(ERA_SNAP_PARQUET)
        snap["month_end"] = pd.to_datetime(snap["month_end"])
        if ERA_SCALER_JSON.exists():
            sc = json.loads(ERA_SCALER_JSON.read_text(encoding="utf-8"))
        else:
            fit = snap[snap["month_end"] <= "2021-12-31"]
            sc = {c: {"mean": float(fit[c].mean()), "std": float(fit[c].std())}
                  for c in ERA_COLS}
            ERA_SCALER_JSON.write_text(json.dumps(sc), encoding="utf-8")
            log.info("era scaler fit on <=2021 snapshots -> %s", ERA_SCALER_JSON)
        self.mu = np.array([sc[c]["mean"] for c in ERA_COLS], dtype="float64")
        self.sd = np.array([max(sc[c]["std"], 1e-9) for c in ERA_COLS], dtype="float64")
        self._by_tour: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for tour, g in snap.groupby("tour"):
            g = g.sort_values("month_end")
            me = g["month_end"].to_numpy()
            vals = g[ERA_COLS].to_numpy(dtype="float64")
            self._by_tour[str(tour)] = (me, vals)
        self._fallback = np.zeros(K_ERA, dtype="float32")

    def lookup(self, tour: str, date: pd.Timestamp) -> np.ndarray:
        got = self._by_tour.get(str(tour))
        if got is None:
            return self._fallback
        me, vals = got
        i = int(np.searchsorted(me, np.datetime64(date), side="right")) - 1
        if i < 0:
            i = 0
        v = (vals[i] - self.mu) / self.sd
        return v.astype("float32")


class EraPairDataset(DualClockPairDataset):
    """DualClockPairDataset + 每个 anchor/target 窗口结束日期的时代向量。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.era = EraSnapshot()
        self._tour = {pid: str(g["tour"].iloc[0])
                      for pid, g in self._by_player.items()}

    def __getitem__(self, i: int):
        pid, e = self.anchors[i]
        ends, _ = self._targets[i]
        if self.fixed_delta is not None:
            d = self.fixed_delta
        else:
            d = int(ends[np.random.randint(len(ends))]) - e
        dd = int((self._date_at(pid, e + d) - self._date_at(pid, e)).days)
        tour = self._tour[pid]
        era_cur = self.era.lookup(tour, self._date_at(pid, e))
        era_tgt = self.era.lookup(tour, self._date_at(pid, e + d))
        return self._slice(pid, e), self._slice(pid, e + d), (d, dd), era_cur, era_tgt


def collate_era(batch):
    cur, tgt, deltas = collate_dual([(b[0], b[1], b[2]) for b in batch])
    era_cur = torch.from_numpy(np.stack([b[3] for b in batch]))
    era_tgt = torch.from_numpy(np.stack([b[4] for b in batch]))
    return cur, tgt, deltas, era_cur, era_tgt


class EraModelV6(CareerTrajModelV6):
    """v6 + K 个时代 token（CLS 之后，recency 不衰减）+ era 掩码重建头。"""

    def __init__(self, *args, n_era: int = K_ERA, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_era = n_era
        d = self.d_model
        self.era_embs = nn.Parameter(torch.randn(n_era, d) * 0.02)
        self.era_mask_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.era_recon_head = nn.Linear(d, 1)

    def _make_etok(self, era, era_mask, dtype):
        """默认：tok_i = v_i * e_i；掩码位用 era_mask_emb。子类可覆盖。"""
        etok = era.to(dtype).unsqueeze(-1) * self.era_embs.unsqueeze(0)
        if era_mask is not None:
            mk = self.era_mask_emb.to(dtype).view(1, 1, -1).expand_as(etok)
            etok = torch.where(era_mask.unsqueeze(-1), mk, etok)
        return etok

    def _attn_bias(self, L_full: int, pad_mask, device, dtype):
        # 位置布局：[CLS, era x K, matches x L]；L_full = L + K + 1
        lam = F.softplus(self.decay_theta).to(dtype)
        n_match = L_full - self.n_era - 1
        dist = torch.arange(n_match - 1, -1, -1, device=device, dtype=dtype)
        dist = torch.cat([torch.zeros(self.n_era + 1, device=device, dtype=dtype), dist])
        bias = -lam.view(1, -1, 1, 1) * dist.view(1, 1, 1, L_full)
        if pad_mask is not None:
            B = pad_mask.shape[0]
            key_pad = torch.cat(
                [torch.zeros(B, self.n_era + 1, dtype=torch.bool, device=device),
                 pad_mask], dim=1)
            bias = bias.expand(B, -1, -1, -1).masked_fill(
                key_pad.view(B, 1, 1, L_full), float("-inf"))
        return bias

    def forward(self, numeric, surface, tier, era=None, era_mask=None,
                masked_positions=None, pad_mask=None):
        from .model_v2 import Time2Vec, _rope_angles, apply_rope  # noqa: F401
        B, L, _ = numeric.shape
        x = numeric
        if masked_positions is not None:
            mask_vec = self.mask_token.to(x.dtype).view(1, 1, -1).expand_as(x)
            x = torch.where(masked_positions.unsqueeze(-1), mask_vec, x)
        h = self.num_proj(x) + self.surface_emb(surface) + self.tier_emb(tier)
        if self.days_idx >= 0:
            t = numeric[:, :, self.days_idx: self.days_idx + 1]
            h = h + self.time2vec(t.to(h.dtype))
        cls = self.cls_token.expand(B, -1, -1)
        # ---- era tokens（默认 tok_i = v_i * e_i；子类可覆盖 _make_etok）----
        if era is None:
            era = torch.zeros(B, self.n_era, device=h.device, dtype=h.dtype)
        etok = self._make_etok(era, era_mask, h.dtype)
        h = torch.cat([cls, etok, h], dim=1)
        h = self.emb_norm(self.emb_dropout(h))
        cos, sin = _rope_angles(h.size(1), self.d_model // self.n_heads,
                                h.device, h.dtype)
        attn_bias = self._attn_bias(h.size(1), pad_mask, h.device, h.dtype)
        for blk in self.blocks:
            h = blk(h, cos, sin, attn_bias)
        h = self.final_norm(h)
        era_h = h[:, 1: 1 + self.n_era]
        token_h = h[:, 1 + self.n_era:]
        return {
            "state": h[:, 0],
            "token_h": token_h,
            "recon": self.recon_head(token_h),
            "proj": F.normalize(self.proj_head(h[:, 0]), dim=-1),
            "era_recon": self.era_recon_head(era_h).squeeze(-1),
        }


def build_model_era(cfg: dict, device: str) -> EraModelV6:
    base = _build_v6(cfg, "cpu")
    kw = dict(n_numeric=base.num_proj[0].in_features,
              n_surface=base.surface_emb.num_embeddings,
              n_tier=base.tier_emb.num_embeddings,
              d_model=base.d_model, n_layers=len(base.blocks),
              n_heads=base.n_heads, dim_ff=base.blocks[0].ffn[0].out_features,
              dropout=base.dropout if hasattr(base, "dropout") else 0.1,
              max_len=512, proj_dim=base.proj_head[-1].out_features,
              days_idx=base.days_idx)
    m = cfg["model"]
    kw.update(dropout=m["dropout"], max_len=cfg["data"]["max_len"],
              init_half_life=m.get("init_half_life", 15.0))
    return EraModelV6(n_era=K_ERA, **kw).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pretrain_v26_era_hoxp_s42.yaml")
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
    predictor = DualClockPredictor(DYN_DIM).to(device)

    use_mask = cfg.get("tasks", {}).get("mask_recon", {}).get("enabled", False)
    mask_ratio = cfg.get("tasks", {}).get("mask_recon", {}).get("mask_ratio", 0.15)
    mask_w = cfg.get("tasks", {}).get("mask_recon", {}).get("loss_weight", 1.0)
    log.info("v26-era | K=%d era_w=%.2f mask=%.2f drop=%.2f | delta %d-%d",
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
            # era dropout：25% 样本整组掩码；其余 30% 随机掩码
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
                pred = predictor(so, deltas)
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
                    out_o = online(
                        cur["numeric"].to(device), cur["surface"].to(device),
                        cur["tier"].to(device), era=era_c.to(device),
                        pad_mask=cur["pad_mask"].to(device))
                    out_t = target(
                        tgt["numeric"].to(device), tgt["surface"].to(device),
                        tgt["tier"].to(device), era=era_t.to(device),
                        pad_mask=tgt["pad_mask"].to(device))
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
        log.info("epoch %d/%d | train %.4f mask %.4f nce %.4f era %.4f | "
                 "val(in) %.5f val(out) %.5f | %s | gamma %.2f | %ds",
                 ep, total_epochs, tr_l, tr_mask / max(nb, 1),
                 tr_nce / max(nb, 1), tr_era / max(nb, 1), va_in, va_out,
                 {d: round(v, 5) for d, v in va.items()},
                 float(predictor.log_gamma.exp()), int(time.time() - t0))
        history.append({"epoch": ep, "train": tr_l, "nce": tr_nce / max(nb, 1),
                        "era": tr_era / max(nb, 1),
                        "val_in": va_in, "val_out": va_out,
                        "val_by_delta": {str(d): v for d, v in va.items()},
                        "gamma": float(predictor.log_gamma.exp())})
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
