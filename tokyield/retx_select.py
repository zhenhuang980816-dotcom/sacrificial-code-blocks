# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Frame selection of the CBG retransmission (rows Q and Q_sel of Table I, Section V-D), CPU only: at the load TokYield
supports, the retransmitted frames are a random fraction (Q, the closed form of analysis.pi_q), the frames of largest
estimated damage reduction per retransmitted block (Q_sel; BS-side costs of the preempted blocks) or of largest
measured damage reduction (oracle), with frame-level time sharing between the two neighbouring loads of the grid.
The preempted blocks of PI are replayed with the draws of Table I and checked against the stored counts.

python -m tokyield.retx_select --results paper_results --analysis paper_results/derived/analysis.json \
    --out paper_results/derived/retx_select.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .analysis import RHO
from .layout import N_CB
from .sim_base import U
from .sim_main import N_SLOT, R, SEED_EVAL, Sim3

OPS = ("awgn_0.1", "awgn_0.01")
TGTS = ("D4", "D8")
LAYS = (("tiles", "PI0", "PI1", "t_clip"), ("keyed", "IL-PI0", "IL-PI1", "k_clip"))
TABLES = {"inv2": "tables_inv2_second.npz", "coco": "tables_coco.npz"}


def flat(x):
    """(slots, draws, users) -> frames in the order (slot, draw, user)."""
    return np.asarray(x, float).reshape(-1)


def replay_kills(sim):
    """preempted blocks of PI (identical for both layouts) per load: (n_load, slots, draws, users, N_CB)."""
    K = np.zeros((len(RHO) - 1, N_SLOT, R, U, N_CB), bool)
    for k, rho in enumerate(RHO[1:]):
        for s in range(N_SLOT):
            for r in range(R):
                K[k, s, r] = sim.pi(s, r, rho)[0]
    return K


def frames_at(d, op, p0, p1, k, kills, cost):
    """Per-frame D0, D1, retransmitted blocks and BS-side score at grid index k (k = 0 is rho = 0)."""
    n = N_SLOT * R * U
    if k == 0:
        base = "IL0" if p0.startswith("IL") else "T0"
        D = flat(d[f"{op}|{base}|0|dino"])
        return D, D.copy(), np.zeros(n), np.zeros(n)
    rho = RHO[k]
    D0, D1 = flat(d[f"{op}|{p0}|{rho:g}|dino"]), flat(d[f"{op}|{p1}|{rho:g}|dino"])
    nx = flat(d[f"{op}|{p1}|{rho:g}|n_retx"])
    kl = kills[k - 1].reshape(n, N_CB)
    img = np.array([U * s + u for s in range(N_SLOT) for r in range(R) for u in range(U)])
    est = (cost[img] * kl).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(nx > 0, est / nx, 0.0)
    return D0, D1, nx, score


def greedy(D0, D1, c, wt, order, dstar):
    """Retransmit frames in `order` (fractionally for the last one) until the weighted damage reaches dstar ->
    extra resources (fraction of the eMBB resources) or inf."""
    dmg = (wt * D0).sum()
    if dmg <= dstar:
        return 0.0
    res = 0.0
    for i in order:
        gain = wt[i] * (D0[i] - D1[i])
        if gain <= 0:
            continue
        need = dmg - dstar
        if gain >= need:
            return res + wt[i] * c[i] * need / gain
        dmg -= gain
        res += wt[i] * c[i]
    return np.inf


def q_setting(d, kills, tab, op, rho_s, dstar, h):
    k1 = int(np.searchsorted(RHO, rho_s))  # RHO[k1 - 1] < rho_s <= RHO[k1]
    k0 = k1 - 1
    w = (rho_s - RHO[k0]) / (RHO[k1] - RHO[k0])
    out = {}
    for lay, p0, p1, ck in LAYS:
        A = frames_at(d, op, p0, p1, k0, kills, tab[ck])
        B = frames_at(d, op, p0, p1, k1, kills, tab[ck])
        D0, D1, nx, sc = (np.concatenate([a, b]) for a, b in zip(A, B))
        n = len(A[0])
        wt = np.concatenate([np.full(n, (1 - w) / n), np.full(n, w / n)])
        c = nx / 48.0
        # random fraction: the closed form of analysis.pi_q on the time-shared pool
        d0, d1, nu = (wt * D0).sum(), (wt * D1).sum(), (wt * c).sum()
        if d0 <= dstar:
            r_rand = 0.0
        elif d1 <= dstar:
            r_rand = (d0 - dstar) / (d0 - d1) * nu
        else:
            r_rand = np.inf
        idx = np.arange(len(D0))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(c > 0, (D0 - D1) / c, np.where(D0 > D1, np.inf, -np.inf))
        o_orc = np.lexsort((idx, -ratio))
        o_bs = np.lexsort((idx, -sc))
        r_orc = greedy(D0, D1, c, wt, o_orc, dstar)
        r_bs = greedy(D0, D1, c, wt, o_bs, dstar)
        Q = lambda r: float((rho_s + r) / (rho_s + h))
        out[lay] = {"random": Q(r_rand), "bs": Q(r_bs), "oracle": Q(r_orc),
                    "retx": {"random": float(r_rand), "bs": float(r_bs), "oracle": float(r_orc)},
                    "D0": float(d0), "D1": float(d1), "nu": float(nu), "w": float(w), "grid": [float(RHO[k0]), float(RHO[k1])]}
    best = {m: min(out, key=lambda lay: out[lay][m]) for m in ("random", "bs", "oracle")}
    return {"per_layout": out, "Q": {m: out[best[m]][m] for m in best}, "best_layout": best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="paper_results")
    ap.add_argument("--analysis", default="paper_results/derived/analysis.json")
    ap.add_argument("--out", default="paper_results/derived/retx_select.json")
    a = ap.parse_args()
    R_ = Path(a.results)
    an = json.load(open(a.analysis))
    sim = Sim3({}, None, SEED_EVAL)
    kills = replay_kills(sim)
    res = {"settings": {}, "checks": {}}
    for name, tfile in TABLES.items():
        d = dict(np.load(R_ / "table1" / f"{name}.npz"))
        tab = dict(np.load(R_ / "costs" / tfile))
        assert (tab["idx"][:N_SLOT * U] == np.arange(N_SLOT * U)).all()
        t1 = an[f"table1_{name}"]
        h = t1["h"]
        # replay check: preempted and retransmitted blocks per frame against the stored counts
        chk = {}
        for op in OPS:
            for lay, p0, p1, _ in LAYS:
                for k, rho in enumerate(RHO[1:]):
                    nk = kills[k].sum(-1)
                    ok_k = (nk == d[f"{op}|{p1}|{rho:g}|n_kill"]).mean() * 0.5 + (nk == d[f"{op}|{p0}|{rho:g}|n_kill"]).mean() * 0.5
                    chk[f"{op}|{lay}|{rho:g}|n_kill"] = float(ok_k)
                    nx_rep = np.zeros(nk.shape)
                    for s in range(N_SLOT):
                        for r in range(R):
                            nx_rep[s, r] = 6 * sim.pi(s, r, rho)[1].sum(-1)
                    chk[f"{op}|{lay}|{rho:g}|n_retx"] = float((nx_rep == d[f"{op}|{p1}|{rho:g}|n_retx"]).mean())
        res["checks"][name] = {"min_match": min(chk.values()), "n": len(chk)}
        for op in OPS:
            for tgt in TGTS:
                pi = t1["dino"]["ops"][op]["targets"][tgt]["PI"]
                r = q_setting(d, kills, tab, op, pi["rho_s"], pi["dstar"], h)
                r["analysis_random_Q"] = pi["Q"]["est"]
                r["rho_s"], r["dstar"], r["h"] = pi["rho_s"], pi["dstar"], h
                res["settings"][f"{name}|{op}|{tgt}"] = r
    dev = {k: abs(v["Q"]["random"] - v["analysis_random_Q"]) for k, v in res["settings"].items()}
    res["checks"]["random_max_abs_dev"] = max(dev.values())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    for k, v in res["settings"].items():
        q, b = v["Q"], v["best_layout"]
        print(f"{k}: rho_TY {v['rho_s']:.4f}  Q {q['random']:.4f}  Q_sel {q['bs']:.4f}  oracle {q['oracle']:.4f}  "
              f"layouts {b['random']}/{b['bs']}/{b['oracle']}")
    print("checks", json.dumps(res["checks"]))


if __name__ == "__main__":
    main()
