# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Settings of Sections V-C, V-E and V-F on the second ImageNetV2 images (and COCO for the IMP row of Table I): the slot
model generalized to U users, URLLC packets of W code blocks, AWGN background errors at any operating point of
bler.py, and per-user receivers (Halton-MaskGIT 'mg' or nearest-neighbor copying 'nn'). Whole-block preemption only.
Seed 20261109 (the IMP rows: 20261107), 100 slots, 1 or 2 draws.

Schemes: RND, IL-RND, POS, CA, IL-CA, ORC (CA-ORC), IMP (occlusion importance), PI0 and IL-PI0 (PI, IL-PI), CH and
IL-CH (highest block error rate first), and TokYield variants SAC[-opt...] with the options
  s1..s4  depth s (default 3)          sep   non-adjacent tiles          idx   index order (48-bit map)
  noil    other tiles not interleaved  orc   repair costs (6) as costs   rord  sacrificial blocks in random order
  csi     key (1 - eps) c (with sim_fading.py)
SAC without idx is the cost order (ranked tile numbers, 108 bits at s = 3). Zero-load floors: T0, IL0, <variant>0.

python -m tokyield.sim_link --cfg e2_a0.1 --chan awgn_0.1 --prep second --tables paper_results/costs/tables_inv2_second.npz \
    --draws 1 --pols T0 IL0 SAC-idx0 RND POS IL-RND IL-PI0 CA IL-CA ORC SAC-idx --out runs/link/robust.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .context import METRICS, Ctx, known_from, log
from .cost_tables import prep_path
from .layout import CBG, N_CB, keyed, sac_layout, tiles
from .sim_base import poisson_inv

MS, PER = 6, 8
LOADS = (0.02, 0.04, 0.08, 0.16, 0.32)
SEED = 20261109
SNR_N = "368"


def awgn_at(snrs, bl, s):
    """Block error rate of the rate-1/2 code at Es/N0 s (dB): log-linear interpolation of the measured curve,
    continuing the last slope beyond the grid."""
    snrs, lb = np.asarray(snrs), np.log10(np.clip(np.asarray(bl), 1e-7, 1))
    s = np.asarray(s, float)
    out = 10 ** np.interp(s, snrs, lb)
    slope = (lb[-1] - lb[-3]) / (snrs[-1] - snrs[-3])
    hi = s >= snrs[-1]
    out[hi] = np.minimum(10 ** lb[-1], 10 ** (lb[-1] + slope * (s[hi] - snrs[-1])))
    out[s <= snrs[0]] = 10 ** lb[0]
    return out


def parse_sac(name):
    """'SAC-s2-sep-idx' -> dict(s, rule, order, interleave, cost, rord[, csi])."""
    o = {"s": 3, "rule": "cheapest", "order": "cost", "interleave": True, "cost": "clip", "rord": False}
    for t in name.split("-")[1:]:
        if t[0] == "s" and t[1:].isdigit():
            o["s"] = int(t[1:])
        elif t == "sep":
            o["rule"] = "sep"
        elif t == "idx":
            o["order"] = "index"
        elif t == "noil":
            o["interleave"] = False
        elif t == "orc":
            o["cost"] = t
        elif t == "rord":
            o["rord"] = True
        elif t == "csi":
            o["csi"] = True
        else:
            raise ValueError(name)
    return o


def header(o):
    """Bitmap share h of (18) as a fraction of the frame's data resources: the 48-bit map (index order) or the 6-bit
    numbers of the S = 6 s ranked tiles (cost order), plus a 16-bit CRC, coded at rate 1/4 with QPSK into a header
    block that URLLC does not preempt; a data block takes 184 resource elements (168 + 16 bits at rate 1/2)."""
    bits = 48 if o["order"] == "index" else 6 * 6 * o["s"]
    return 2 * (bits + 16) / (48 * 184)


class Sim4:
    def __init__(self, U, W, n_slot, R, seed, chan, bt):
        self.U, self.W, self.cap = U, W, U * PER
        rng = np.random.default_rng(seed)
        self.V = rng.random((n_slot, R, MS))
        self.UC = rng.random((n_slot, R, U, N_CB))
        self.PERM = np.argsort(rng.random((n_slot, R, MS, self.cap)), -1)
        op = bt["ops"][chan]
        if chan.startswith("awgn"):
            self.P = np.full((n_slot, R, U, N_CB), op["p"][SNR_N])
        else:  # frequency-selective fading: sim_fading.Sim4F sets the block error rates
            self.P = None

    def need(self, s, r, rho):
        lam = rho * self.U * N_CB / (MS * self.W)
        return [min(self.W * poisson_inv(self.V[s, r, t], lam), self.cap) for t in range(MS)]

    def cand(self, t):
        return [(u, j) for u in range(self.U) for j in range(PER * t, PER * t + PER)]

    def by_cost(self, s, r, rho, c, kills_tie=False):
        kill = np.zeros((self.U, N_CB), bool)
        for t, nd in enumerate(self.need(s, r, rho)):
            C = self.cand(t)
            if kills_tie:  # POS: cost, then fewer preempted blocks in the frame, then index
                for _ in range(nd):
                    k = kill.sum(1)
                    x = min((x for x in C if not kill[x]), key=lambda x: (c[x], k[x[0]], x))
                    kill[x] = True
            else:
                for x in sorted(C, key=lambda x: (c[x], x))[:nd]:
                    kill[x] = True
        return kill

    def rnd(self, s, r, rho):
        kill = np.zeros((self.U, N_CB), bool)
        for t, nd in enumerate(self.need(s, r, rho)):
            C = self.cand(t)
            for q in self.PERM[s, r, t][:nd]:
                kill[C[q]] = True
        return kill

    def pi(self, s, r, rho):
        """CBG-packed content-agnostic preemption (as sim_main.Sim3.pi) -> kill, touched groups."""
        U = self.U
        kill = np.zeros((U, N_CB), bool)
        touched = np.zeros((U, N_CB // CBG), bool)
        uo = [(s + k) % U for k in range(U)]
        rank = {u: n for n, u in enumerate(uo)}
        for t, nd in enumerate(self.need(s, r, rho)):
            while nd > 0:
                grp = {}
                for u in uo:
                    for j in range(PER * t, PER * t + PER):
                        if not kill[u, j]:
                            grp.setdefault((u, j // CBG), []).append(j)
                if not grp:
                    break
                u, g = min(grp, key=lambda x: (not touched[x], -len(grp[x]), rank[x[0]], x[1]))
                take = grp[(u, g)][:nd]
                kill[u, take] = True
                touched[u, g] = True
                nd -= len(take)
        return kill, touched

    def sac(self, s, r, rho, lay, rord=False, csi=False):
        """Rule (16); rord: the sacrificial blocks in a random order (same draws as RND); csi: key (1 - eps) c."""
        kill = np.zeros((self.U, N_CB), bool)
        for t, nd in enumerate(self.need(s, r, rho)):
            if nd == 0:
                continue
            C = self.cand(t)
            if csi:
                key = lambda x: ((1 - self.P[s, r][x]) * lay[x[0]][2][x[1]], x)
            else:
                key = lambda x: (lay[x[0]][2][x[1]], x)
            sacr = [x for x in C if lay[x[0]][1][x[1]]]
            if rord:
                rank = {x: int(np.where(self.PERM[s, r, t] == C.index(x))[0][0]) for x in sacr}
                sacr = sorted(sacr, key=lambda x: rank[x])
            else:
                sacr = sorted(sacr, key=key)
            order = sacr + sorted([x for x in C if not lay[x[0]][1][x[1]]], key=key)
            for x in order[:nd]:
                kill[x] = True
        return kill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--prep", required=True, help="second, coco or a prep npz (rows 0..n_img-1)")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--bler", default="paper_results/link/bler_points.json")
    ap.add_argument("--chan", default="awgn_0.1")
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--w", type=int, default=2)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--n_img", type=int, default=400)
    ap.add_argument("--rx", default="mg", help="'mg' or 'nn' for every user, or per user via --rx_list")
    ap.add_argument("--rx_list", nargs="*", default=None)
    ap.add_argument("--loads", type=float, nargs="*", default=list(LOADS))
    ap.add_argument("--pols", nargs="*", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    U = a.users
    n_slot = a.n_img // U
    R = a.draws
    rx = a.rx_list or [a.rx] * U
    tab = dict(np.load(a.tables))
    bt = json.load(open(a.bler))
    sim = Sim4(U, a.w, a.n_img // U, a.draws, a.seed, a.chan, bt)
    gidx = np.arange(U * n_slot)
    nimg = U * (a.n_img // U)
    cost_tab = {("CA", "mg"): tab["t_clip"], ("CA", "nn"): tab.get("tnn_clip"),
                ("ORC", "mg"): tab["t_dino"], ("ORC", "nn"): tab.get("tnn_dino"),
                ("IL-CA", "mg"): tab.get("k_clip")}
    prior = {"mg": tab["t_dino"][:nimg].mean(0), "nn": tab["tnn_dino"][:nimg].mean(0) if "tnn_dino" in tab else None}
    sac_cost = {"clip": lambda n, x: tab["t_clip" if x == "mg" else "tnn_clip"][n],
                "orc": lambda n, x: tab["t_dino" if x == "mg" else "tnn_dino"][n]}
    f = Path(a.out)
    f.parent.mkdir(parents=True, exist_ok=True)
    res = dict(np.load(f)) if f.exists() else {}
    res[f"{a.cfg}|meta"] = np.array([U, a.w, n_slot, R])
    ctx = Ctx(gidx, prep=prep_path(a.prep))
    T = tiles()
    if "IMP" in a.pols:
        cost_tab[("IMP", "mg")] = ctx.occlusion(gidx)
        res[f"{a.cfg}|imp_cost"] = cost_tab[("IMP", "mg")]

    def run(pol, rho):
        key = f"{a.cfg}|{pol}|{rho:g}"
        if f"{key}|dino" in res:
            return
        base = pol[:-1] if pol.endswith("0") and pol not in ("PI0", "IL-PI0") else pol
        lays = None
        if base.startswith("SAC"):
            o = parse_sac(base)
            lays = [sac_layout(int(gidx[n]), sac_cost[o["cost"]](n, rx[n % U]), o["s"], o["rule"], o["interleave"],
                               o["order"]) for n in range(len(gidx))]
            res[f"{a.cfg}|{base}|header"] = np.array(header(o))
        jobs, nk, ne, nx = [], [], [], []
        for s in range(n_slot):
            for r in range(R):
                touched = np.zeros((U, N_CB // CBG), bool)
                P = sim.P[s, r]
                if rho == 0:
                    kill = np.zeros((U, N_CB), bool)
                elif base in ("RND", "IL-RND"):
                    kill = sim.rnd(s, r, rho)
                elif base in ("PI0", "IL-PI0"):
                    kill, touched = sim.pi(s, r, rho)
                elif base == "POS":
                    kill = sim.by_cost(s, r, rho, np.stack([prior[x] for x in rx]), kills_tie=True)
                elif base in ("CA", "ORC", "IL-CA", "IMP"):
                    kill = sim.by_cost(s, r, rho, np.stack([cost_tab[(base, rx[u])][U * s + u] for u in range(U)]))
                elif base in ("CH", "IL-CH"):  # the blocks of highest block error rate first
                    kill = sim.by_cost(s, r, rho, -sim.P[s, r])
                elif base.startswith("SAC"):
                    o = parse_sac(base)
                    kill = sim.sac(s, r, rho, lays[U * s:U * s + U], o["rord"], o.get("csi", False))
                else:
                    raise ValueError(pol)
                er = kill | (sim.UC[s, r] < P)
                for u in range(U):
                    n = U * s + u
                    g = int(gidx[n])
                    lay = lays[n][0] if lays else (keyed(g) if base.startswith("IL") else T)
                    jobs.append((g, rx[u], known_from(lay, np.where(er[u])[0])))
                    nk.append(int(kill[u].sum()))
                    ne.append(int(er[u].sum()))
                    nx.append(int(CBG * touched[u].sum()))
        dm = ctx.evaluate(jobs)
        shp = (n_slot, R, U)
        for m in METRICS:
            res[f"{key}|{m}"] = dm[m].reshape(shp)
        res[f"{key}|n_kill"] = np.array(nk).reshape(shp)
        res[f"{key}|n_erased"] = np.array(ne).reshape(shp)
        if base.startswith(("PI", "IL-PI")):
            res[f"{key}|n_retx"] = np.array(nx).reshape(shp)
        tmp = Path(str(f) + ".tmp.npz")
        np.savez(tmp, **res)
        tmp.replace(f)
        log(f"{key}: erased {np.mean(ne):.2f} killed {np.mean(nk):.2f} retx {np.mean(nx):.2f}, "
            f"repairs so far {ctx.n_eval}")

    for pol in a.pols:
        if pol in ("T0", "IL0") or (pol.endswith("0") and pol.startswith("SAC")):
            run(pol, 0.0)
            continue
        for rho in a.loads:
            run(pol, rho)
    log(f"{a.cfg} done:", " ".join(a.pols))


if __name__ == "__main__":
    main()
