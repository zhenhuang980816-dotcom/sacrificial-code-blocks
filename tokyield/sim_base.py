# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Slot model of Section II and the content-agnostic and content-aware preemption schemes of Section V-A.

A slot carries U = 4 eMBB users, one frame of N = 48 code blocks each, over T = 6 mini-slots (block j in mini-slot
j // 8, so a mini-slot holds U P = 32 blocks). The URLLC arrivals of a mini-slot are Poisson(lambda) and every packet
takes W = 2 blocks of its arrival mini-slot, so the demand is n_t = min(W A_t, U P) and the load is
rho = T lambda W / (U N). A scheme either preempts whole blocks (erased) or spreads the URLLC resources over a set of
blocks, each failing with the block error rate p(eps) of bler.py (PRP, IL-PRP, and CA-ORC when cheaper); every other
block fails with p(0) (AWGN operating points with block error rates of 10 % and 1 %). Common random numbers across
schemes, loads and operating points.

Schemes: RND, PRP, SPR, POS (position prior: the mean repair cost of other images), IL-RND, IL-PRP, CA, IL-CA (BS-side
costs (7) of the spatial and interleaved layouts) and ORC (CA-ORC: repair costs (6)).

The main function runs the reference curves of the calibration of the depth (sim_main.py calibrate) on the first
ImageNetV2 images:
python -m tokyield.sim_base --ref paper_results/costs/first_images --bler paper_results/link/bler_punctured.json \
    --out runs/calibration
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .context import METRICS, Ctx, known_from, log
from .layout import N_CB, fps_order, keyed, load_tables, tile_dist, tiles

U, MS, PER, W = 4, 6, 8, 2
CAP = U * PER
LOADS = (0.02, 0.04, 0.08, 0.16, 0.32)
N_SLOT, R = 100, 2
OPS = ("awgn_0.1", "awgn_0.01")
MAIN = ("RND", "PRP", "SPR", "POS", "IL-RND", "IL-PRP", "CA", "IL-CA")
THIN_M = (8, 16, 32)
SEED = 20261106


def lam_of(rho):
    return rho * U * N_CB / (MS * W)


def poisson_inv(v, lam):
    n, p = 0, math.exp(-lam)
    c = p
    while c < v and n < 500:
        n += 1
        p *= lam / n
        c += p
    return n


class Sim:
    def __init__(self, ev, at, ptab):
        self.ev, self.ptab = ev, ptab
        self.fps_rank = np.argsort(fps_order())
        self.dist = tile_dist()
        self.pc_mg = at["t_dino"].mean(0)
        rng = np.random.default_rng(SEED)
        self.V = rng.random((N_SLOT, R, MS))
        self.UC = rng.random((N_SLOT, R, U, N_CB))
        self.PERM = np.argsort(rng.random((N_SLOT, R, MS, CAP)), -1)

    def need(self, s, r, rho):
        lam = lam_of(rho)
        return [min(W * poisson_inv(self.V[s, r, t], lam), CAP) for t in range(MS)]

    def costs(self, name, s, rx):
        ev, P = self.ev, [4 * s + u for u in range(U)]
        mg = [x == "mg" for x in rx]
        pick = lambda a, b: np.stack([ev[a][p] if m else ev[b][p] for p, m in zip(P, mg)])
        if name == "CA":
            return pick("t_clip", "tnn_clip")
        if name == "ORC":
            return pick("t_dino", "tnn_dino")
        if name == "IL-CA":
            return np.stack([ev["k_clip"][p] for p in P])
        if name == "POS":
            return np.stack([self.pc_mg for m in mg])
        raise ValueError(name)

    def decide(self, name, s, r, rho, p, rx):
        """-> kill (U, 48) bool, eps (U, 48), number of mini-slots choosing to spread the URLLC resources."""
        kill = np.zeros((U, N_CB), bool)
        eps = np.zeros((U, N_CB))
        need = self.need(s, r, rho)
        n_thin = 0
        cand = lambda t: [(u, j) for u in range(U) for j in range(PER * t, PER * t + PER)]
        c = None if name in ("RND", "PRP", "IL-RND", "IL-PRP", "SPR") else self.costs(name, s, rx)
        p0 = p[0]
        for t in range(MS):
            nd = need[t]
            if nd == 0:
                continue
            C = cand(t)
            if name in ("RND", "IL-RND"):
                for q in self.PERM[s, r, t][:nd]:
                    kill[C[q]] = True
            elif name in ("PRP", "IL-PRP"):
                for uj in C:
                    eps[uj] = nd / CAP
            elif name == "SPR":
                kills = kill.sum(1)
                for _ in range(nd):
                    av = [u for u in range(U) if any(not kill[u, j] for j in range(PER * t, PER * t + PER))]
                    u = min(av, key=lambda x: (kills[x], (x - s) % U))
                    js = [j for j in range(PER * t, PER * t + PER) if not kill[u, j]]
                    done = np.where(kill[u])[0]
                    if len(done):
                        j = max(js, key=lambda x: (self.dist[x, done].min(), -self.fps_rank[x]))
                    else:
                        j = min(js, key=lambda x: self.fps_rank[x])
                    kill[u, j] = True
                    kills[u] += 1
            elif name == "POS":
                kills = kill.sum(1)
                for _ in range(nd):
                    u, j = min(((u, j) for u, j in C if not kill[u, j]), key=lambda x: (c[x], kills[x[0]], x))
                    kill[u, j] = True
                    kills[u] += 1
            else:
                order = sorted(C, key=lambda x: (c[x], x))
                opts = [("kill", sum((1 - p0) * c[x] for x in order[:nd]))]
                if name == "ORC":  # CA-ORC may spread the demand over the Mx cheapest blocks instead
                    for Mx in THIN_M:
                        if nd <= Mx:
                            e = nd / Mx
                            pe = p[int(round(e * 32))]
                            opts.append((Mx, sum((pe - p0) * c[x] for x in order[:Mx])))
                best = min(opts, key=lambda o: o[1])  # ties keep the first option (kill)
                if best[0] == "kill":
                    for x in order[:nd]:
                        kill[x] = True
                else:
                    n_thin += 1
                    for x in order[:best[0]]:
                        eps[x] = nd / best[0]
        return kill, eps, n_thin

    def erased(self, s, r, kill, eps, p):
        pe = np.asarray(p)[np.rint(eps * 32).astype(int)]
        return kill | (self.UC[s, r] < pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="folder of the cost tables of the first images")
    ap.add_argument("--bler", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev, at = load_tables(a.ref)
    bt = json.load(open(a.bler))
    ptab = {op: bt["points"][op]["p"] for op in OPS}
    sim = Sim(ev, at, ptab)
    gidx = ev["idx"]
    ctx = Ctx(gidx[:U * N_SLOT])
    T = tiles()
    f = out / "reference.npz"
    res = dict(np.load(f)) if f.exists() else {}
    res["need"] = np.array([[[sum(sim.need(s, r, rho)) for rho in LOADS] for r in range(R)] for s in range(N_SLOT)])

    def run(cfg, op, name, rho):
        key = f"{cfg}|{op}|{name}|{rho:g}"
        if f"{key}|dino" in res:
            return
        rx = ("mg",) * U
        il = name.startswith("IL") or name == "IL0"
        jobs, nk, ne, nt = [], [], [], []
        for s in range(N_SLOT):
            for r in range(R):
                if rho == 0:
                    kill, eps, n_thin = np.zeros((U, N_CB), bool), np.zeros((U, N_CB)), 0
                else:
                    kill, eps, n_thin = sim.decide(name, s, r, rho, ptab[op], rx)
                er = sim.erased(s, r, kill, eps, ptab[op])
                for u in range(U):
                    g = int(gidx[4 * s + u])
                    P = keyed(g) if il else T
                    jobs.append((g, rx[u], known_from(P, np.where(er[u])[0])))
                    nk.append(int(kill[u].sum()))
                    ne.append(int(er[u].sum()))
                nt.append(n_thin)
        dm = ctx.evaluate(jobs)
        for m in METRICS:
            res[f"{key}|{m}"] = dm[m].reshape(N_SLOT, R, U)
        res[f"{key}|n_kill"] = np.array(nk).reshape(N_SLOT, R, U)
        res[f"{key}|n_erased"] = np.array(ne).reshape(N_SLOT, R, U)
        res[f"{key}|n_thin"] = np.array(nt).reshape(N_SLOT, R)
        np.savez(f, **res)
        log(f"{key}: erased {np.mean(ne):.2f} killed {np.mean(nk):.2f} spread {np.mean(nt):.2f}, "
            f"repairs so far {ctx.n_eval}")

    for op in OPS:
        run("main", op, "T0", 0)
        run("main", op, "IL0", 0)
        for name in MAIN:
            for rho in LOADS:
                run("main", op, name, rho)
    log("reference curves done")


if __name__ == "__main__":
    main()
