"""预训练入口（规格书 §3.2/§3.3）。

用法：
  python -m careertraj.pretrain                # 全量训练（configs/pretrain.yaml）
  python -m careertraj.pretrain --smoke        # 子集 2 epoch 冒烟测试

验收口径（HANDOFF §5-3）：val 重建 Smooth L1 < 0.35（单独报 masked 重建损失）。

v3 附加任务（configs/pretrain_v3.yaml，全部用窗口内已有信号）：
  level_style : level 头预测 [elo_diff, opp_elo, opp_rank_log1p]（窗口末场），
                对抗头经 GRL 反向，促使表征中 style 不含水平信息；
  next_task   : token_h[t] 预测 t+1 场的 [won, days_since_prev]。
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .clusters import WINDOW_CLUSTERS_PARQUET, build_clusters, load_clusters
from .dataset import (
    SURFACE_VOCAB,
    TIER_VOCAB,
    TOKEN_SCALER_JSON,
    WindowTokenDataset,
    collate,
    fit_token_scaler,
    numeric_channels,
)
from .model import CareerTrajModel, masked_recon_loss, multi_positive_infonce
from .paths import RESULTS_DIR

log = logging.getLogger("pretrain")

CKPT_DIR = RESULTS_DIR / "checkpoints"
METRICS_JSON = RESULTS_DIR / "tables" / "pretrain_metrics.json"


def load_cfg(path: str = "pretrain.yaml") -> dict:
    from .paths import PROJECT_ROOT

    return yaml.safe_load((PROJECT_ROOT / "configs" / path).read_text(encoding="utf-8"))


def make_mask(numeric: torch.Tensor, ratio: float, gen: torch.Generator) -> torch.Tensor:
    B, L, _ = numeric.shape
    return torch.rand(B, L, generator=gen, device=numeric.device) < ratio


def run_epoch(model, loader, cfg, device, optimizer=None, gen=None, scheduler=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    mc = cfg["tasks"]
    chans = numeric_channels()
    tot = {"mask": 0.0, "con": 0.0, "level": 0.0, "adv": 0.0, "next": 0.0, "n": 0}
    for batch in loader:
        numeric = batch["numeric"].to(device)
        nan_mask = batch["nan_mask"].to(device)
        surface = batch["surface"].to(device)
        tier = batch["tier"].to(device)
        cluster = batch["cluster"].to(device)
        masked = make_mask(numeric, mc["mask_ratio"], gen)
        if "pad_mask" in batch:
            masked = masked & ~batch["pad_mask"].to(device)
        use_amp = cfg["optim"].get("bf16", False) and device == "cuda"
        with torch.set_grad_enabled(training), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=use_amp
        ):
            mkwargs = {}
            if "opp_idx" in batch and cfg["model"].get("arch") in ("v4", "v5"):
                mkwargs["opp"] = batch["opp_idx"].to(device)
            if cfg["model"].get("arch") == "v6":
                mkwargs["pad_mask"] = batch["pad_mask"].to(device)
            out = model(numeric, surface, tier, masked_positions=masked, **mkwargs)
            loss_mask = masked_recon_loss(out["recon"], numeric, masked, nan_mask)
            loss = mc["mask_loss_weight"] * loss_mask
            loss_con = numeric.new_zeros(())
            if mc["contrastive"]["enabled"]:
                loss_con = multi_positive_infonce(
                    out["proj"], cluster, tau=mc["contrastive"]["tau"]
                )
                loss = loss + mc["contrastive"]["loss_weight"] * loss_con
            loss_level = numeric.new_zeros(())
            loss_adv = numeric.new_zeros(())
            ls_cfg = mc.get("level_style", {})
            if ls_cfg.get("enabled") and "level_pred" in out:
                idx = torch.tensor([chans.index(c) for c in ls_cfg["level_channels"]],
                                   device=numeric.device)
                tgt = numeric[:, -1, idx]  # 窗口末场的水平/对手强度（归一化值）
                loss_level = F.smooth_l1_loss(out["level_pred"].float(), tgt.float())
                loss_adv = F.smooth_l1_loss(out["adv_level_pred"].float(), tgt.float())
                loss = (loss + ls_cfg.get("level_weight", 0.2) * loss_level
                        + ls_cfg.get("adv_weight", 0.1) * loss_adv)
            loss_next = numeric.new_zeros(())
            nt_cfg = mc.get("next_task", {})
            if nt_cfg.get("enabled") and "next_pred" in out:
                idx = torch.tensor([chans.index(c) for c in nt_cfg["channels"]],
                                   device=numeric.device)
                pred = out["next_pred"][:, :-1, :].float()      # token t -> t+1
                tgt = numeric[:, 1:, idx].float()
                loss_next = F.smooth_l1_loss(pred, tgt)
                loss = loss + nt_cfg.get("weight", 0.2) * loss_next
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        bs = numeric.size(0)
        tot["mask"] += float(loss_mask.detach()) * bs
        tot["con"] += float(loss_con.detach()) * bs
        tot["level"] += float(loss_level.detach()) * bs
        tot["adv"] += float(loss_adv.detach()) * bs
        tot["next"] += float(loss_next.detach()) * bs
        tot["n"] += bs
    n = tot["n"]
    return {"mask_l1": tot["mask"] / n, "contrastive": tot["con"] / n,
            "level": tot["level"] / n, "adv": tot["adv"] / n, "next": tot["next"] / n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="子集快速验证管线")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--config", default="pretrain.yaml", help="configs/ 下的配置文件名")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_cfg(args.config)
    if args.smoke:
        cfg["smoke"]["enabled"] = True
    if args.epochs:
        cfg["optim"]["epochs"] = args.epochs

    torch.manual_seed(cfg["optim"]["seed"])
    np.random.seed(cfg["optim"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s", device)
    if device == "cuda":
        log.info("gpu: %s", torch.cuda.get_device_name(0))

    # 前置产物：token scaler + 簇标签
    if not TOKEN_SCALER_JSON.exists():
        log.info("fitting token scaler (train only) ...")
        fit_token_scaler()
    if cfg["tasks"]["contrastive"]["enabled"] and not WINDOW_CLUSTERS_PARQUET.exists():
        log.info("building window clusters (k-means, train only) ...")
        build_clusters(n_clusters=cfg["tasks"]["contrastive"]["n_clusters"],
                       seed=cfg["optim"]["seed"])
    clusters = load_clusters() if cfg["tasks"]["contrastive"]["enabled"] else {}

    max_w = cfg["smoke"]["max_windows"] if cfg["smoke"]["enabled"] else None
    epochs = cfg["smoke"]["epochs"] if cfg["smoke"]["enabled"] else cfg["optim"]["epochs"]
    ds_train = WindowTokenDataset("train", cfg["data"]["window_size"], clusters, max_w)
    ds_val = WindowTokenDataset("val", cfg["data"]["window_size"], clusters, max_w)
    log.info("train windows: %d | val windows: %d", len(ds_train), len(ds_val))

    gen = torch.Generator(device="cpu").manual_seed(cfg["optim"]["seed"])
    loader_args = dict(
        batch_size=cfg["optim"]["batch_size"],
        collate_fn=collate,
        num_workers=cfg["data"]["num_workers"],
    )
    dl_train = DataLoader(ds_train, shuffle=True, generator=gen, **loader_args)
    dl_val = DataLoader(ds_val, shuffle=False, **loader_args)

    arch = cfg["model"].get("arch", "v1")
    model_kwargs = dict(
        n_numeric=len(numeric_channels()),
        n_surface=len(SURFACE_VOCAB),
        n_tier=len(TIER_VOCAB),
        d_model=cfg["model"]["d_model"],
        n_layers=cfg["model"]["n_layers"],
        n_heads=cfg["model"]["n_heads"],
        dim_ff=cfg["model"]["dim_ff"],
        dropout=cfg["model"]["dropout"],
        max_len=cfg["data"]["max_len"],
        proj_dim=cfg["model"]["proj_dim"],
    )
    if arch in ("v2", "v3"):
        chans = numeric_channels()
        model_kwargs["days_idx"] = chans.index("days_since_prev")
        if arch == "v3":
            from .model_v3 import CareerTrajModelV3

            for k in ("level_channels", "next_channels", "adv_lambda"):
                if k in cfg["model"]:
                    model_kwargs[k] = cfg["model"][k]
            model = CareerTrajModelV3(**model_kwargs).to(device)
        else:
            from .model_v2 import CareerTrajModelV2

            model = CareerTrajModelV2(**model_kwargs).to(device)
    elif arch == "v4":
        chans = numeric_channels()
        model_kwargs["days_idx"] = chans.index("days_since_prev")
        model_kwargs["n_opp"] = cfg["model"].get("n_opp", 4096)
        from .model_v4 import CareerTrajModelV4

        model = CareerTrajModelV4(**model_kwargs).to(device)
    elif arch == "v5":
        chans = numeric_channels()
        model_kwargs["days_idx"] = chans.index("days_since_prev")
        model_kwargs["n_opp"] = cfg["model"].get("n_opp", 4096)
        for k in ("plr_k", "plr_m", "plr_sigma"):
            if k in cfg["model"]:
                model_kwargs[k] = cfg["model"][k]
        from .model_v5 import CareerTrajModelV5

        model = CareerTrajModelV5(**model_kwargs).to(device)
    elif arch == "v6":
        chans = numeric_channels()
        model_kwargs["days_idx"] = chans.index("days_since_prev")
        if "init_half_life" in cfg["model"]:
            model_kwargs["init_half_life"] = cfg["model"]["init_half_life"]
        from .model_v6 import CareerTrajModelV6

        model = CareerTrajModelV6(**model_kwargs).to(device)
    else:
        model = CareerTrajModel(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("model params: %.2fM", n_params / 1e6)

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"]
    )
    total_steps = epochs * len(dl_train)
    warmup = cfg["optim"]["warmup_steps"]

    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    mask_gen = torch.Generator(device=device).manual_seed(cfg["optim"]["seed"])

    run_name = cfg.get("run_name", "pretrain")
    ckpt_path = CKPT_DIR / f"{run_name}_best.pt"
    metrics_path = METRICS_JSON.with_name(f"{run_name}_metrics.json")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_val = float("inf")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, dl_train, cfg, device, opt, mask_gen, sched)
        va = run_epoch(model, dl_val, cfg, device, gen=mask_gen)
        history.append({"epoch": ep, "train": tr, "val": va, "secs": round(time.time() - t0, 1)})
        log.info(
            "epoch %d/%d | train mask %.4f con %.4f lvl %.4f adv %.4f nxt %.4f | "
            "val mask %.4f con %.4f lvl %.4f adv %.4f nxt %.4f | %.0fs",
            ep, epochs,
            tr["mask_l1"], tr["contrastive"], tr["level"], tr["adv"], tr["next"],
            va["mask_l1"], va["contrastive"], va["level"], va["adv"], va["next"],
            time.time() - t0,
        )
        if va["mask_l1"] < best_val:
            best_val = va["mask_l1"]
            torch.save(
                {"model": model.state_dict(), "cfg": cfg, "epoch": ep, "val": va},
                ckpt_path,
            )
    metrics_path.write_text(json.dumps({"history": history, "best_val": best_val}, indent=1))
    log.info("best val mask_l1: %.4f (acceptance < %.2f)",
             best_val, cfg["acceptance"]["val_smooth_l1_max"])
    log.info("checkpoint -> %s", ckpt_path)


if __name__ == "__main__":
    main()
