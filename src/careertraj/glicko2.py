"""Glicko-2 基线（规格书 §5）。

按 date + tourney_id + match_num 时序逐场更新（与 Elo 复现口径一致）。
数学按 Glickman 原文：Illinois 算法求波动率，τ 约束步长。

产出 data/processed/glicko2.parquet（一场一行，赛前评分）：
  match_uid, date, tour, winner_id, loser_id,
  w_g2, l_g2, w_g2_rd, l_g2_rd, g2_prob（胜者赛前期望胜率）

用法：python -m careertraj.glicko2
"""
from __future__ import annotations

import logging
import math

import pandas as pd
import yaml

from .paths import MATCHES_PARQUET, PROCESSED_DIR, PROJECT_ROOT

log = logging.getLogger("glicko2")

G2_PARQUET = PROCESSED_DIR / "glicko2.parquet"
CONFIG_PATH = PROJECT_ROOT / "configs" / "glicko2.yaml"

Q = math.log(10) / 400.0  # = 1/173.7178 的组成因子


def load_cfg() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


class _Player:
    __slots__ = ("mu", "phi", "sigma")

    def __init__(self, rating: float, rd: float, vol: float, scale: float):
        self.mu = (rating - 1500.0) / scale   # Glicko-2 尺度
        self.phi = rd / scale
        self.sigma = vol


def _g(phi: float) -> float:
    return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / (math.pi * math.pi))


def _e(mu: float, mu_j: float, phi_j: float) -> float:
    return 1.0 / (1.0 + math.exp(-_g(phi_j) * (mu - mu_j)))


def _new_volatility(sigma: float, phi: float, v: float, delta: float, tau: float, tol: float) -> float:
    a = math.log(sigma * sigma)
    delta2 = delta * delta
    phi2_v = phi * phi + v

    def f(x: float) -> float:
        ex = math.exp(x)
        num = ex * (delta2 - phi2_v - ex)
        den = 2.0 * (phi2_v + ex) ** 2
        return num / den - (x - a) / (tau * tau)

    A = a
    B = a - 1.0 if delta2 > phi2_v else a
    if delta2 <= phi2_v:
        k = 1
        while f(a - k * tau) < 0:
            k += 1
        B = a - k * tau
    fA, fB = f(A), f(B)
    while abs(B - A) > tol:
        C = A + (A - B) * fA / (fB - fA)
        fC = f(C)
        if fC * fB <= 0:
            A, fA = B, fB
        else:
            fA /= 2.0
        B, fB = C, fC
    return math.exp(A / 2.0)


def _update(p: _Player, opp_mu: float, opp_phi: float, score: float, cfg: dict) -> None:
    """单场结果（score: 1=胜 0=负）后的 Glicko-2 更新（原地修改）。"""
    g = _g(opp_phi)
    e = _e(p.mu, opp_mu, opp_phi)
    v = 1.0 / (g * g * e * (1.0 - e))
    delta = v * g * (score - e)
    sigma_new = _new_volatility(
        p.sigma, p.phi, v, delta, cfg["tau"], cfg["convergence_tol"]
    )
    phi_star = math.sqrt(p.phi * p.phi + sigma_new * sigma_new)
    phi_new = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
    p.mu = p.mu + phi_new * phi_new * g * (score - e)
    p.phi = phi_new
    p.sigma = sigma_new


def build(save: bool = True) -> pd.DataFrame:
    cfg = load_cfg()["glicko2"]
    scale = cfg["scale"]
    m = pd.read_parquet(
        MATCHES_PARQUET,
        columns=["tour", "date", "tourney_id", "match_num", "winner_id", "loser_id",
                 "tier", "is_team"],
    )
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values(["date", "tourney_id", "match_num"], kind="mergesort").reset_index(drop=True)

    players: dict[str, _Player] = {}

    def get(pid: str) -> _Player:
        p = players.get(pid)
        if p is None:
            p = _Player(cfg["init_rating"], cfg["init_rd"], cfg["init_vol"], scale)
            players[pid] = p
        return p

    n = len(m)
    w_g2 = [0.0] * n
    l_g2 = [0.0] * n
    w_rd = [0.0] * n
    l_rd = [0.0] * n
    prob = [0.0] * n
    wids = m["winner_id"].to_numpy()
    lids = m["loser_id"].to_numpy()
    for i in range(n):
        w, l = get(wids[i]), get(lids[i])
        w_g2[i] = w.mu * scale + 1500.0
        l_g2[i] = l.mu * scale + 1500.0
        w_rd[i] = w.phi * scale
        l_rd[i] = l.phi * scale
        # 期望胜率：用对手 RD 折算（Glickman 原式），仅作输出不进入更新
        prob[i] = 1.0 / (1.0 + math.exp(-_g(l.phi) * (w.mu - l.mu)))
        # 用赛前快照更新双方（避免同场先后更新互相影响）
        w_mu, w_phi = w.mu, w.phi
        l_mu, l_phi = l.mu, l.phi
        _update(w, l_mu, l_phi, 1.0, cfg)
        _update(l, w_mu, w_phi, 0.0, cfg)

    out = m[["tour", "date", "tourney_id", "match_num", "winner_id", "loser_id",
             "tier", "is_team"]].copy()
    out["match_uid"] = (
        out["tour"] + "|" + out["date"].dt.strftime("%Y-%m-%d") + "|"
        + out["tourney_id"] + "|" + out["match_num"].astype(str)
    )
    out["w_g2"], out["l_g2"] = w_g2, l_g2
    out["w_g2_rd"], out["l_g2_rd"] = w_rd, l_rd
    out["g2_prob"] = prob
    out = out.drop(columns=["tier", "is_team"])  # 评估时从 matches 重新关联
    if save:
        out.to_parquet(G2_PARQUET, index=False)
        log.info("saved -> %s (%d matches)", G2_PARQUET, len(out))
    return out


def evaluate(g2: pd.DataFrame | None = None) -> dict:
    cfg = load_cfg()["eval"]
    if g2 is None:
        g2 = pd.read_parquet(G2_PARQUET)
    m = pd.read_parquet(MATCHES_PARQUET, columns=["tour", "date", "tourney_id", "match_num",
                                                  "tier", "is_team"])
    m["date"] = pd.to_datetime(m["date"])
    m["match_uid"] = (
        m["tour"] + "|" + m["date"].dt.strftime("%Y-%m-%d") + "|"
        + m["tourney_id"] + "|" + m["match_num"].astype(str)
    )
    df = g2.merge(m[["match_uid", "tier", "is_team"]], on="match_uid", how="left")
    mask = df["date"] >= pd.Timestamp(cfg["date_start"])
    if cfg["exclude_team"]:
        mask &= ~df["is_team"].astype(bool)
    ev = df[mask]
    acc = float((ev["w_g2"] > ev["l_g2"]).mean())
    import numpy as np

    log_loss = float(-np.log(ev["g2_prob"].clip(1e-9)).mean())
    res = {"accuracy_2010plus": acc, "log_loss": log_loss, "n_matches": int(len(ev))}
    log.info("Glicko-2 2010+ accuracy: %.4f on %d matches", acc, len(ev))
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    g2 = build()
    print(evaluate(g2))
