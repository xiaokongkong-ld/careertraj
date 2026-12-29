"""审稿补实验 2a 后续：v12（无跨度条件）的复制当前状态对照。

与 drift_copy_control.py 相同协议，对象换成 pretrain_v12_nospan_best.pt。
输出 results/tables/drift_copy_control_v12.json
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from careertraj.paths import RESULTS_DIR  # noqa: E402
from careertraj.pretrain_v12 import (  # noqa: E402
    HorizonPairDataset, HorizonPredictor, build_model, collate_horizon, pair_loss,
)

log = logging.getLogger(__name__)

DELTAS = [10, 20, 60, 90, 120]
WS = 60


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(RESULTS_DIR / "checkpoints" / "pretrain_v12_nospan_best.pt",
                      map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    online = build_model(cfg, device); online.load_state_dict(ckpt["model"]); online.eval()
    target = build_model(cfg, device); target.load_state_dict(ckpt["target"]); target.eval()
    predictor = HorizonPredictor(cfg["model"]["d_model"], blind=True).to(device)
    predictor.load_state_dict(ckpt["predictor"]); predictor.eval()

    out = {}
    for d in DELTAS:
        ds = HorizonPairDataset("val", WS, fixed_delta=d)
        dl = DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate_horizon)
        s_pred = s_copy = 0.0
        n = 0
        with torch.no_grad():
            for cur, tgt, deltas in dl:
                out_o = online(cur["numeric"].to(device), cur["surface"].to(device),
                               cur["tier"].to(device), pad_mask=cur["pad_mask"].to(device))
                out_t = target(tgt["numeric"].to(device), tgt["surface"].to(device),
                               tgt["tier"].to(device), pad_mask=tgt["pad_mask"].to(device))
                s_now = F.normalize(out_o["state"], dim=-1)
                s_fut = F.normalize(out_t["state"], dim=-1)
                pred = predictor(out_o["state"], deltas.to(device))
                s_pred += float(F.mse_loss(F.normalize(pred, dim=-1), s_fut)) * len(deltas)
                s_copy += float(F.mse_loss(s_now, s_fut)) * len(deltas)
                n += len(deltas)
        out[d] = {"pairs": n, "predictor_mse": s_pred / n, "copy_mse": s_copy / n,
                  "improvement_x": (s_copy / n) / (s_pred / n)}
        log.info("delta=%3d pairs=%6d | predictor %.3e | copy %.3e | gain %.2fx",
                 d, n, s_pred / n, s_copy / n, out[d]["improvement_x"])
    path = RESULTS_DIR / "tables" / "drift_copy_control_v12.json"
    path.write_text(json.dumps(out, indent=1))
    log.info("saved %s", path)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
