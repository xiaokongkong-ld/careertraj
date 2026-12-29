"""T1 轻量监督序列基线：GRU / 1D-CNN 端到端 + 冻结状态线性探针。

动机（KDD D&B）：把基线矩阵封死。与 fig6_t1_scratch.py 同队列、同窗口、
同 3x5 选手级分层 CV、pooled OOF 协议；Transformer 基座替换为：
  gru      : Linear -> 2 层 GRU（隐藏 128），pad-aware mean-pool
  cnn      : Linear -> 3 个残差 Conv1d 块（kernel 5），pad-aware mean-pool
  linprobe : 冻结主模型嵌入 mean-pool + LogisticRegression（无需 GPU）

窗口级表示随后送入与 scratch 完全相同的 TemporalHead（窗口 GRU + 注意力池化）。
目标与论文表 1 对齐：slam1 / top5 / top10 / top20，多任务一次训练。

用法：
  python -m careertraj.experiments.fig6_t1_seqsup --arm gru
  python -m careertraj.experiments.fig6_t1_seqsup --arm cnn
  python -m careertraj.experiments.fig6_t1_seqsup --arm linprobe \
      --emb-tag pretrain_v18_dual_hoxp_s42_best_2005_v2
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..paths import PROCESSED_DIR, RESULTS_DIR, TABLES_DIR
from ..dataset import SURFACE_VOCAB, TIER_VOCAB
from .fig6_t1 import build_features, build_handcrafted, build_labels
from .fig6_t1_finetune import (PlayerWindowDataset, TemporalHead,
                               collate_players)

log = logging.getLogger("fig6_t1_seqsup")

TARGETS = ("slam1", "top5", "top10", "top20")


def slam_counts() -> pd.Series:
    """生涯大满贯单打冠军数（tier==G, round==F, won==1）。"""
    pm = pd.read_parquet(
        PROCESSED_DIR / "player_matches_v2.parquet",
        columns=["player_id", "tier", "round", "won"])
    pm["player_id"] = pm["player_id"].astype(str)
    g = pm[(pm["tier"] == "G") & (pm["round"] == "F") & (pm["won"] == 1)]
    return g.groupby("player_id").size()


def build_target_matrix(players: list[str]) -> np.ndarray:
    lab = build_labels(); lab.index = lab.index.astype(str)
    sc = slam_counts()
    y = np.zeros((len(players), len(TARGETS)), dtype=np.float32)
    for j, t in enumerate(TARGETS):
        if t == "slam1":
            y[:, j] = np.array([1.0 if sc.get(p, 0) >= 1 else 0.0 for p in players])
        else:
            thr = int(t.replace("top", ""))
            y[:, j] = (lab.loc[players, "best_rank"].to_numpy() <= thr).astype(np.float32)
    return y


# ---------------------------------------------------------------- encoders
class WindowEncoder(nn.Module):
    """单场 token 序列 -> 窗口向量。numeric + surface/tier 嵌入。"""

    def __init__(self, c_in: int, n_surf: int, n_tier: int,
                 d: int = 128, arm: str = "gru", dropout: float = 0.1):
        super().__init__()
        self.emb_s = nn.Embedding(n_surf, 8)
        self.emb_t = nn.Embedding(n_tier, 8)
        self.proj = nn.Linear(c_in + 16, d)
        self.arm = arm
        if arm == "gru":
            self.enc = nn.GRU(d, d, num_layers=2, batch_first=True,
                              dropout=dropout)
        else:
            self.enc = nn.ModuleList([
                nn.Conv1d(d, d, kernel_size=5, padding=2) for _ in range(3)])
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, numeric, surface, tier, pad):
        # numeric [N,L,C], surface/tier [N,L], pad [N,L] True=pad
        x = torch.cat([numeric, self.emb_s(surface), self.emb_t(tier)], dim=-1)
        x = self.proj(x)
        if self.arm == "gru":
            x, _ = self.enc(x)
        else:
            h = x.transpose(1, 2)
            for conv in self.enc:
                h = h + torch.nn.functional.gelu(conv(h))
            x = h.transpose(1, 2)
        x = self.drop(self.norm(x))
        valid = (~pad).unsqueeze(-1).float()
        denom = valid.sum(dim=1).clamp_min(1.0)
        return (x * valid).sum(dim=1) / denom


class SeqSupModel(nn.Module):
    """窗口编码器 + 与 scratch 相同的 TemporalHead（多任务输出）。"""

    def __init__(self, c_in: int, n_surf: int, n_tier: int, n_targets: int,
                 d: int = 128, arm: str = "gru"):
        super().__init__()
        self.win = WindowEncoder(c_in, n_surf, n_tier, d=d, arm=arm)
        self.head = TemporalHead(d_model=d, hidden=128, dropout=0.4)
        self.head.out = nn.Sequential(nn.Dropout(0.4), nn.Linear(2 * 128, n_targets))

    def forward(self, batch, device):
        numeric = batch["numeric"].to(device)
        surface = batch["surface"].to(device)
        tier = batch["tier"].to(device)
        pad = batch["pad"].to(device)
        wmask = batch["wmask"].to(device)
        B, W, L, C = numeric.shape
        h = self.win(numeric.reshape(B * W, L, C),
                     surface.reshape(B * W, L),
                     tier.reshape(B * W, L),
                     pad.reshape(B * W, L))
        H = h.reshape(B, W, -1)
        return self.head(H, wmask)


# ---------------------------------------------------------------- training
def train_one_fold(model, data, tr_players, ytr, device, seed,
                   max_epochs: int = 60, patience: int = 12):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(tr_players))
    strat = ytr[:, TARGETS.index("top20")]
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=seed,
                                      stratify=strat)
    tr_p = [tr_players[i] for i in tr_idx]
    va_p = [tr_players[i] for i in va_idx]
    y_tr, y_va = ytr[tr_idx], ytr[va_idx]

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    pw = []
    for j in range(ytr.shape[1]):
        neg, pos = float((y_tr[:, j] == 0).sum()), float((y_tr[:, j] == 1).sum())
        pw.append(min(neg / max(pos, 1.0), 3.0))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device))

    def predict(players):
        model.eval()
        out = np.zeros((len(players), ytr.shape[1]), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(players), 16):
                chunk = players[s:s + 16]
                batch = collate_players([(data.items(p), 0.0) for p in chunk],
                                        augment=False, rng=np.random.default_rng(0))
                out[s:s + len(chunk)] = torch.sigmoid(
                    model(batch, device)).cpu().numpy()
        return out

    best_auc, best_state, bad = -np.inf, None, 0
    for ep in range(max_epochs):
        model.train()
        order = rng.permutation(len(tr_p))
        for s in range(0, len(order), 16):
            sel = order[s:s + 16]
            batch = collate_players([(data.items(tr_p[i]), float(0.0)) for i in sel],
                                    augment=True, rng=rng)
            logits = model(batch, device)
            yb = torch.from_numpy(y_tr[sel]).to(device)
            loss = lossf(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        p_va = predict(va_p)
        aucs = [roc_auc_score(y_va[:, j], p_va[:, j])
                for j in range(ytr.shape[1]) if len(np.unique(y_va[:, j])) > 1]
        auc = float(np.mean(aucs)) if aucs else 0.5
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, predict, best_auc


def run_cv(arm: str, data, players, y, device, repeats: int, seed0: int = 42):
    oof = np.zeros_like(y); cnt = np.zeros(len(players), dtype=int)
    rng = np.random.default_rng(seed0)          # CV folds: same stream as fig6_t1_topn
    seed_rng = np.random.default_rng(7)         # training seeds: separate stream
    t0 = time.time()
    for r in range(repeats):
        skf = StratifiedKFold(5, shuffle=True,
                              random_state=int(rng.integers(0, 2**31 - 1)))
        for fold, (tr, te) in enumerate(skf.split(players, y[:, TARGETS.index("top20")])):
            sample = data.items(players[0])[0]
            model = SeqSupModel(sample["numeric"].shape[-1],
                                len(SURFACE_VOCAB),
                                len(TIER_VOCAB),
                                y.shape[1], arm=arm).to(device)
            model, predict, best = train_one_fold(
                model, data, [players[i] for i in tr], y[tr], device,
                seed=int(seed_rng.integers(0, 2**31 - 1)))
            oof[te] += predict([players[i] for i in te])
            cnt[te] += 1
            log.info("arm=%s r=%d fold=%d val_auc=%.4f (%.0fs)",
                     arm, r, fold, best, time.time() - t0)
    oof /= np.maximum(cnt, 1)[:, None]
    return oof


def run_linprobe(emb_tag: str, players, y, repeats: int = 3,
                 window_end: int | None = None):
    meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{emb_tag}_meta.parquet")
    X = np.load(PROCESSED_DIR / f"embeddings_{emb_tag}.npy", mmap_mode="r")
    emb = build_features(meta, np.asarray(X), pool="mean", window_end=window_end)
    emb.index = emb.index.astype(str)
    common = [p for p in players if p in emb.index]
    Xm = np.nan_to_num(emb.loc[common].to_numpy(dtype="float64"), nan=0.0)
    ym = y[[players.index(p) for p in common]]
    oof = np.zeros_like(ym); cnt = np.zeros(len(common), dtype=int)
    rng = np.random.default_rng(42)
    for _ in range(repeats):
        skf = StratifiedKFold(5, shuffle=True,
                              random_state=int(rng.integers(0, 2**31 - 1)))
        for tr, te in skf.split(Xm, ym[:, TARGETS.index("top20")]):
            for j in range(ym.shape[1]):
                m = make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=2000))
                m.fit(Xm[tr], ym[tr, j])
                oof[te, j] += m.predict_proba(Xm[te])[:, 1]
            cnt[te] += 1
    oof /= np.maximum(cnt, 1)[:, None]
    return oof, common, ym


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["gru", "cnn", "linprobe"])
    ap.add_argument("--emb-tag", default="pretrain_v18_dual_hoxp_s42_best_2005_v2")
    ap.add_argument("--windows-name", default="state_windows_2005_v2.parquet")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--window-end", type=int, default=50,
                    help="严格的生涯早期截止：只用 end_career_match_no<=window_end 的窗口")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    data = PlayerWindowDataset(60, window_end=args.window_end, max_windows=7,
                               windows_name=args.windows_name)
    lab = build_labels(); lab.index = lab.index.astype(str)
    first = lab["first_match_date"].astype(str)
    cohort = lab[(lab["n_matches"] >= 60) &
                 (first >= "2005-01-01") & (first <= "2016-12-31")].index
    # 与表 1 官方行完全一致的 1,138 人：队列 ∩ 窗口 ≥3 ∩ 手工特征 ∩ 三种子嵌入
    hand = build_handcrafted(args.windows_name, window_end=args.window_end); hand.index = hand.index.astype(str)
    emb_idx = None
    for tag in (args.emb_tag,
                "pretrain_v18_dual_hoxp_s123_best_2005_v2",
                "pretrain_v18_dual_hoxp_s2024_best_2005_v2"):
        meta = pd.read_parquet(PROCESSED_DIR / f"embeddings_{tag}_meta.parquet")
        X = np.load(PROCESSED_DIR / f"embeddings_{tag}.npy", mmap_mode="r")
        emb = build_features(meta, np.asarray(X), pool="mean",
                             window_end=args.window_end)
        emb.index = emb.index.astype(str)
        emb_idx = set(emb.index) if emb_idx is None else (emb_idx & set(emb.index))
    players = [str(p) for p in cohort
               if str(p) in data.player_windows and str(p) in hand.index
               and str(p) in emb_idx]
    y = build_target_matrix(players)
    log.info("cohort %d; positives %s", len(players),
             {t: int(y[:, j].sum()) for j, t in enumerate(TARGETS)})

    if args.arm == "linprobe":
        oof, used, ym = run_linprobe(args.emb_tag, players, y, args.repeats,
                                     window_end=args.window_end)
        players_out, y_out = used, ym
    else:
        oof = run_cv(args.arm, data, players, y, args.device, args.repeats)
        players_out, y_out = players, y

    aucs = {}
    for j, t in enumerate(TARGETS):
        aucs[t] = float(roc_auc_score(y_out[:, j], oof[:, j]))
    log.info("OOF AUC %s", aucs)
    out = {"arm": args.arm, "emb_tag": args.emb_tag, "n_players": len(players_out),
           "window_end": args.window_end,
           "targets": {t: {"auc": aucs[t],
                           "n_pos": int(y_out[:, j].sum())}
                       for j, t in enumerate(TARGETS)}}
    stem = f"fig6_t1_seqsup_{args.arm}"
    if args.window_end is not None:
        stem += f"_w{args.window_end}"
    np.save(TABLES_DIR / f"{stem}_oof.npy", oof)
    (TABLES_DIR / f"{stem}.json").write_text(json.dumps(out, indent=2))
    log.info("saved %s", TABLES_DIR / f"{stem}.json")


if __name__ == "__main__":
    main()
