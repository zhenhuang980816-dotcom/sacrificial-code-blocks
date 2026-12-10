# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Other numbers N of code blocks per frame (tiles of TH x TW tokens) and T of mini-slots (Table III, Section V-E), with
the slot model of sim_link.py on the second ImageNetV2 images, AWGN background errors with the block error rate p0 of
the operating point, Halton-MaskGIT repair. One code block group holds N / 8 blocks.

  tables   single-tile repair costs (6) and BS-side costs (7) of the N tiles of every image (t_dino, t_clip, t_lpips)
  sim      the floors T0, IL0, SAC0 and RND, POS, IL-RND, IL-PI0, CA and TokYield (SAC) at the loads of sim_link.py,
           TokYield with depth --s (set by the overflow rule of Section V-E) and the 48-bit or N-bit map

python -m tokyield.sim_size tables --prep second --th 4 --tw 6 --out runs/sizes/tables_n24.npz
python -m tokyield.sim_size sim --prep second --tables runs/sizes/tables_n24.npz --th 4 --tw 6 --t 6 --w 1 --s 2 \
    --order index --cfg e7_n24 --out runs/sizes/e7.npz
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .context import METRICS, Ctx, known_from, log
from .cost_tables import prep_path
from .sim_base import poisson_inv

G = 24
N_TOK = G * G
LOADS = (0.02, 0.04, 0.08, 0.16, 0.32)
SEED = 20261109


def tiles_g(th, tw):
    tr, tc = G // th, G // tw
    return np.array([[(a * th + r) * G + b * tw + c for r in range(th) for c in range(tw)]
                     for a in range(tr) for b in range(tc)])


def keyed_g(i, n, m):
    return np.random.default_rng(10_000 + int(i)).permutation(N_TOK).reshape(n, m)


def header_g(n, m, s, t, order):
    """Bitmap share h of (18) for N blocks of M tokens: a map of N bits (index order) or ceil(log2 N)-bit numbers of
    the S = s T ranked tiles (cost order), plus a 16-bit CRC, at rate 1/4 with QPSK, as a fraction of the frame's data
    resource elements (14 M + 16 bits per block at rate 1/2 with QPSK)."""
    bits = n if order == "index" else s * t * math.ceil(math.log2(n))
    return 2 * (bits + 16) / (n * (14 * m + 16))


def sac_layout_g(i, cost, s, T, P, Tl, order="index"):
    """layout.sac_layout for N = T P blocks of the tiles Tl: the S = s T cheapest tiles ranked by cost or by tile
    number, placed in snake order at the first s positions of the T mini-slots, the other tokens permuted with key
    30000 + i into the remaining blocks. Returns tokens per block (N, M), sacrificial flags (N,), block costs (N,)."""
    cost = np.asarray(cost, float)
    N, M = Tl.shape
    S = s * T
    sel = np.argsort(cost, kind="stable")[:S]
    sel = np.sort(sel) if order == "index" else sel[np.argsort(cost[sel], kind="stable")]
    lay = np.zeros((N, M), int)
    sac = np.zeros(N, bool)
    bc = np.zeros(N)
    for r, j in enumerate(sel):
        q, k = divmod(r, T)
        b = P * (k if q % 2 == 0 else T - 1 - k) + q
        lay[b], sac[b], bc[b] = Tl[j], True, cost[j]
    tile_of = np.empty(N_TOK, int)
    tile_of[Tl.ravel()] = np.repeat(np.arange(N), M)
    rest = np.setdiff1d(np.arange(N_TOK), Tl[sel].ravel())
    perm = np.random.default_rng(30_000 + int(i)).permutation(rest)
    for n, b in enumerate(np.where(~sac)[0]):
        lay[b] = perm[n * M:(n + 1) * M]
        bc[b] = cost[tile_of[lay[b]]].mean()
    return lay, sac, bc


class SimG:
    """sim_link.Sim4 with N = T P blocks per user, AWGN background errors with probability p0, one CBG = N / 8 blocks."""

    def __init__(self, U, W, T, P, n_slot, R, seed, p0):
        self.U, self.W, self.T, self.P, self.N, self.cap = U, W, T, P, T * P, U * P
        self.cbg = self.N // 8
        rng = np.random.default_rng(seed)
        self.V = rng.random((n_slot, R, T))
        self.UC = rng.random((n_slot, R, U, self.N))
        self.PERM = np.argsort(rng.random((n_slot, R, T, self.cap)), -1)
        self.p0 = p0

    def need(self, s, r, rho):
        lam = rho * self.U * self.N / (self.T * self.W)
        return [min(self.W * poisson_inv(self.V[s, r, t], lam), self.cap) for t in range(self.T)]

    def cand(self, t):
        return [(u, j) for u in range(self.U) for j in range(self.P * t, self.P * t + self.P)]

    def by_cost(self, s, r, rho, c, kills_tie=False):
        kill = np.zeros((self.U, self.N), bool)
        for t, nd in enumerate(self.need(s, r, rho)):
            C = self.cand(t)
            if kills_tie:
                for _ in range(nd):
                    k = kill.sum(1)
                    x = min((x for x in C if not kill[x]), key=lambda x: (c[x], k[x[0]], x))
                    kill[x] = True
            else:
                for x in sorted(C, key=lambda x: (c[x], x))[:nd]:
                    kill[x] = True
        return kill

    def rnd(self, s, r, rho):
        kill = np.zeros((self.U, self.N), bool)
        for t, nd in enumerate(self.need(s, r, rho)):
            C = self.cand(t)
            for q in self.PERM[s, r, t][:nd]:
                kill[C[q]] = True
        return kill

    def pi(self, s, r, rho):
        U, P, cbg = self.U, self.P, self.cbg
        kill = np.zeros((U, self.N), bool)
        touched = np.zeros((U, 8), bool)
        uo = [(s + k) % U for k in range(U)]
        rank = {u: n for n, u in enumerate(uo)}
        for t, nd in enumerate(self.need(s, r, rho)):
            while nd > 0:
                grp = {}
                for u in uo:
                    for j in range(P * t, P * t + P):
                        if not kill[u, j]:
                            grp.setdefault((u, j // cbg), []).append(j)
                if not grp:
                    break
                u, g = min(grp, key=lambda x: (not touched[x], -len(grp[x]), rank[x[0]], x[1]))
                take = grp[(u, g)][:nd]
                kill[u, take] = True
                touched[u, g] = True
                nd -= len(take)
        return kill

    def sac(self, s, r, rho, lay):
        """Rule (16)."""
        kill = np.zeros((self.U, self.N), bool)
        for t, nd in enumerate(self.need(s, r, rho)):
            if nd == 0:
                continue
            C = self.cand(t)
            key = lambda x: (lay[x[0]][2][x[1]], x)
            order = sorted([x for x in C if lay[x[0]][1][x[1]]], key=key) + \
                sorted([x for x in C if not lay[x[0]][1][x[1]]], key=key)
            for x in order[:nd]:
                kill[x] = True
        return kill


def tables(a):
    Tl = tiles_g(a.th, a.tw)
    N = len(Tl)
    gidx = np.arange(a.n_img)
    ctx = Ctx(gidx, prep=prep_path(a.prep))
    f = Path(a.out)
    f.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(int(g), "mg", known_from(Tl, [j])) for g in gidx for j in range(N)]
    dm = ctx.evaluate(jobs)
    res = {"idx": gidx, "th": np.array(a.th), "tw": np.array(a.tw)}
    for m in ("dino", "clip", "lpips"):
        res[f"t_{m}"] = dm[m].reshape(len(gidx), N)
    tmp = Path(str(f) + ".tmp.npz")
    np.savez(tmp, **res)
    tmp.replace(f)
    log(f"tables {N} tiles of {a.th} x {a.tw} tokens, {len(gidx)} images, repairs {ctx.n_eval}")


def sim(a):
    Tl = tiles_g(a.th, a.tw)
    N, M = Tl.shape
    T, U, W = a.t, a.users, a.w
    assert N % T == 0 and N % 8 == 0
    P = N // T
    n_slot = a.n_img // U
    R = a.draws
    tab = dict(np.load(a.tables))
    assert tab["t_dino"].shape[1] == N
    bt = json.load(open(a.bler))
    p0 = float(bt["ops"][a.chan]["p"]["368"])
    sim_ = SimG(U, W, T, P, a.n_img // U, a.draws, a.seed, p0)
    gidx = np.arange(U * (a.n_img // U))
    prior = tab["t_dino"][:len(gidx)].mean(0)
    lays = [sac_layout_g(int(g), tab["t_clip"][n], a.s, T, P, Tl, a.order) for n, g in enumerate(gidx)]
    f = Path(a.out)
    f.parent.mkdir(parents=True, exist_ok=True)
    res = dict(np.load(f)) if f.exists() else {}
    res[f"{a.cfg}|meta"] = np.array([U, W, n_slot, R, N, T, P, a.s, int(a.order == "index")])
    res[f"{a.cfg}|SAC|header"] = np.array(header_g(N, M, a.s, T, a.order))
    res[f"{a.cfg}|p0"] = np.array(p0)
    ctx = Ctx(gidx, prep=prep_path(a.prep))

    def run(pol, rho):
        key = f"{a.cfg}|{pol}|{rho:g}"
        if f"{key}|dino" in res:
            return
        base = pol[:-1] if pol in ("SAC0",) else pol
        jobs, nk = [], []
        for s in range(n_slot):
            for r in range(R):
                if rho == 0:
                    kill = np.zeros((U, N), bool)
                elif base in ("RND", "IL-RND"):
                    kill = sim_.rnd(s, r, rho)
                elif base == "IL-PI0":
                    kill = sim_.pi(s, r, rho)
                elif base == "POS":
                    kill = sim_.by_cost(s, r, rho, np.stack([prior] * U), kills_tie=True)
                elif base == "CA":
                    kill = sim_.by_cost(s, r, rho, np.stack([tab["t_clip"][U * s + u] for u in range(U)]))
                elif base == "SAC":
                    kill = sim_.sac(s, r, rho, lays[U * s:U * s + U])
                else:
                    raise ValueError(pol)
                er = kill | (sim_.UC[s, r] < p0)
                for u in range(U):
                    n = U * s + u
                    g = int(gidx[n])
                    lay = lays[n][0] if base == "SAC" else (keyed_g(g, N, M) if base.startswith("IL") else Tl)
                    jobs.append((g, "mg", known_from(lay, np.where(er[u])[0])))
                    nk.append(int(kill[u].sum()))
        dm = ctx.evaluate(jobs)
        shp = (n_slot, R, U)
        for m in METRICS:
            res[f"{key}|{m}"] = dm[m].reshape(shp)
        res[f"{key}|n_kill"] = np.array(nk).reshape(shp)
        tmp = Path(str(f) + ".tmp.npz")
        np.savez(tmp, **res)
        tmp.replace(f)
        log(f"{key}: killed {np.mean(nk):.2f}, repairs so far {ctx.n_eval}")

    for pol in a.pols:
        if pol in ("T0", "IL0", "SAC0"):
            run(pol, 0.0)
            continue
        for rho in a.loads:
            run(pol, rho)
    log(f"{a.cfg} done:", " ".join(a.pols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tables", "sim"])
    ap.add_argument("--prep", required=True, help="second or a prep npz")
    ap.add_argument("--tables", default=None)
    ap.add_argument("--th", type=int, required=True)
    ap.add_argument("--tw", type=int, required=True)
    ap.add_argument("--t", type=int, default=6)
    ap.add_argument("--w", type=int, default=2)
    ap.add_argument("--s", type=int, default=3)
    ap.add_argument("--order", default="index", choices=["index", "cost"])
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--n_img", type=int, default=400)
    ap.add_argument("--bler", default="paper_results/link/bler_points.json")
    ap.add_argument("--chan", default="awgn_0.1")
    ap.add_argument("--loads", type=float, nargs="*", default=list(LOADS))
    ap.add_argument("--pols", nargs="*", default=["T0", "IL0", "SAC0", "RND", "POS", "IL-RND", "IL-PI0", "CA", "SAC"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--cfg", default="e7")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (tables if a.mode == "tables" else sim)(a)


if __name__ == "__main__":
    main()
