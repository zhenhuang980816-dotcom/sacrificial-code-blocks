# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Main evaluation of Section V (Table I, Figs. 3 to 5, the lower part of Table IV) and the calibration of the depth.

The slot model is sim_base.Sim with its own random numbers (seed 20261107 for the evaluation, 20261106 for the
calibration frames, 20261108 for the second transmission of PI-CBG), 100 slots of 4 users and 2 draws per point. Adds
TokYield with the preemption rule (16) and the CBG-packed preemption of PI and IL-PI, with (PI1, IL-PI1: PI-CBG,
IL-PI-CBG) and without (PI0, IL-PI0) the CBG retransmission of Section IV-C.

  calibrate  the depths s = 1, 2, 3 in cost and index order on the first ImageNetV2 images, the rule of choose_depth
             against the reference curves of sim_base.py -> depth_choice.json (s = 3, index order)
  eval       one data set at both operating points: T0, IL0 (zero-load floors of the spatial and interleaved layouts),
             the schemes of sim_base, PI0, PI1, IL-PI0, IL-PI1 and TokYield as SACN (floor SACN0); SACN-E, SACN-POS,
             SACN-CN and SACN-IMP take the estimated costs, the position prior, the nearest-neighbor copying costs and
             the occlusion importance as costs

python -m tokyield.sim_main calibrate --ref paper_results/costs/first_images --reference runs/calibration/reference.npz \
    --bler paper_results/link/bler_punctured.json --out runs/calibration/candidates.npz \
    --choice runs/calibration/depth_choice.json
python -m tokyield.sim_main eval --prep second --bler paper_results/link/bler_punctured.json \
    --tables paper_results/costs/tables_inv2_second.npz --choice paper_results/calibration/depth_choice.json \
    --pols T0 IL0 RND PRP SPR POS IL-RND IL-PRP PI0 PI1 IL-PI0 IL-PI1 CA IL-CA ORC SACN --out runs/table1/inv2.npz
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from .analysis import supported
from .context import METRICS, Ctx, known_from, log
from .cost_tables import prep_path
from .layout import CBG, N_CB, fps_order, keyed, load_tables, sac_layout, tile_dist, tiles
from .sim_base import CAP, LOADS, MS, OPS, PER, U, Sim

AGN_CAL = ("RND", "PRP", "SPR", "POS", "IL-RND", "IL-PRP")
SEED_CAL, SEED_EVAL, SEED_RETX = 20261106, 20261107, 20261108  # SEED_CAL = the seed of the reference curves
N_SLOT, R = 100, 2
RHO = np.array((0.0,) + LOADS)
CANDS2 = [(s, "cheapest", order) for order in ("cost", "index") for s in (1, 2, 3)]
SACN_VARIANTS = ("SACN", "SACN-E", "SACN-POS", "SACN-CN", "SACN-IMP")


def header_re(bits, n_cb=N_CB, m=12):
    """Bitmap share h of (18): `bits` plus a 16-bit CRC coded at rate 1/4 with QPSK into a header block that URLLC does
    not preempt, as a fraction of the resource elements of the frame's data (rate 1/2, QPSK, 16-bit CRC per block)."""
    return 2 * (bits + 16) / (n_cb * (14 * m + 16))


def header2(s, order):
    """48-bit map for the index order, 6-bit tile numbers of the S = 6 s ranked tiles for the cost order."""
    return header_re(N_CB if order == "index" else 6 * 6 * s)


def label2(s, order):
    return f"SAC-{s}c" if order == "cost" else f"SAC-{s}x"


class Sim3(Sim):
    """sim_base.Sim with its own random numbers and cost tables; adds TokYield and the CBG-packed preemption."""

    def __init__(self, ev, pc, seed, n_slot=N_SLOT, r=R):
        self.ev, self.ptab = ev, None
        self.fps_rank = np.argsort(fps_order())
        self.dist = tile_dist()
        self.pc_mg = pc
        rng = np.random.default_rng(seed)  # same draws and order as sim_base.Sim
        self.V = rng.random((n_slot, r, MS))
        self.UC = rng.random((n_slot, r, U, N_CB))
        self.PERM = np.argsort(rng.random((n_slot, r, MS, CAP)), -1)
        self.UR = np.random.default_rng(SEED_RETX).random((n_slot, r, U, N_CB))

    def sac(self, s, r, rho, lay):
        """Rule (16): the sacrificial blocks of the mini-slot in cost order first, then the cheapest interleaved blocks."""
        kill = np.zeros((U, N_CB), bool)
        for t, nd in enumerate(self.need(s, r, rho)):
            if nd == 0:
                continue
            C = [(u, j) for u in range(U) for j in range(PER * t, PER * t + PER)]
            key = lambda x: (lay[x[0]][2][x[1]], x)
            order = sorted([x for x in C if lay[x[0]][1][x[1]]], key=key) + \
                sorted([x for x in C if not lay[x[0]][1][x[1]]], key=key)
            for x in order[:nd]:
                kill[x] = True
        return kill

    def pi(self, s, r, rho):
        """Content-agnostic preemption packed into as few code block groups as possible -> kill (U, 48), touched
        groups (U, 8): free blocks of groups already to be retransmitted first, then the group with the most free
        blocks in the mini-slot (ties: users in the order (u + slot) mod 4, then the lower group)."""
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


def run(ctx, sim, res, f, key, pol, kind, rho, p, gidx, draws, lays=None):
    """One point: pol in sim_base.Sim.decide's names, 'PI0', 'PI1', 'SAC' (rho = 0: background errors only); kind is
    the layout 'tiles', 'keyed' or 'sac'."""
    if f"{key}|dino" in res:
        return
    T = tiles()
    n_slot = len(gidx) // U
    jobs, nk, ne, nx, ns = [], [], [], [], []
    for s in range(n_slot):
        for r in draws:
            eps = np.zeros((U, N_CB))
            touched = np.zeros((U, N_CB // CBG), bool)
            if rho == 0:
                kill = np.zeros((U, N_CB), bool)
            elif pol == "SAC":
                kill = sim.sac(s, r, rho, lays[U * s:U * s + U])
            elif pol in ("PI0", "PI1"):
                kill, touched = sim.pi(s, r, rho)
            else:
                kill, eps, _ = sim.decide(pol, s, r, rho, p, ("mg",) * U)
            if pol == "PI1":
                # preempted blocks rely on the retransmission alone; the other blocks of a retransmitted group are
                # recovered by combining; blocks outside retransmitted groups keep their first-transmission outcome
                ing = np.repeat(touched, CBG, 1)
                er = (kill & (sim.UR[s, r] < p[0])) | (~kill & ~ing & (sim.UC[s, r] < p[0]))
            else:
                er = sim.erased(s, r, kill, eps, p)
            for u in range(U):
                n = U * s + u
                g = int(gidx[n])
                P = T if kind == "tiles" else (keyed(g) if kind == "keyed" else lays[n][0])
                jobs.append((g, "mg", known_from(P, np.where(er[u])[0])))
                nk.append(int(kill[u].sum()))
                ne.append(int(er[u].sum()))
                nx.append(int(CBG * touched[u].sum()))
                ns.append(int((kill[u] & lays[n][1]).sum()) if kind == "sac" else 0)
    dm = ctx.evaluate(jobs)
    shp = (n_slot, len(draws), U)
    for m in METRICS:
        res[f"{key}|{m}"] = dm[m].reshape(shp)
    res[f"{key}|n_kill"] = np.array(nk).reshape(shp)
    res[f"{key}|n_erased"] = np.array(ne).reshape(shp)
    if pol in ("PI0", "PI1"):
        res[f"{key}|n_retx"] = np.array(nx).reshape(shp)
    if kind == "sac":
        res[f"{key}|n_kill_sac"] = np.array(ns).reshape(shp)
    np.savez(f, **res)
    log(f"{key}: erased {np.mean(ne):.2f} killed {np.mean(nk):.2f} retx {np.mean(nx):.2f}, "
        f"repairs so far {ctx.n_eval}")


def choose_depth(cal, ref, n_slot):
    """Rule of the depth choice on the calibration frames (draw 0, point estimates): g = the smaller gain over the
    best content-agnostic scheme at p0 = 10 % (both targets), q = the smaller ratio to the best of all reference
    schemes at p0 = 1 %; among the candidates with q >= 1, those within 0.01 of the largest g, then the larger q, the
    smaller bitmap share, the smaller depth."""
    def curve(get):
        return np.stack([get(rho)[:n_slot, 0].mean(-1) for rho in RHO], 1).mean(0)[None]

    def L(c, ds):
        return float(supported(c, np.array([ds]))[0][0])

    table = {}
    for s, rule, order in CANDS2:
        lab, h = label2(s, order), header2(s, order)
        row = {}
        for op in OPS:
            C = {}
            for pol in AGN_CAL + ("CA", "IL-CA"):
                base = "IL0" if pol.startswith("IL") else "T0"
                C[pol] = curve(lambda rho: ref[f"main|{op}|{base if rho == 0 else pol}|{rho:g}|dino"])
            sac = curve(lambda rho: cal[f"cal|{op}|{lab}|{rho:g}|dino"])
            rnd = C["RND"][0]
            for tgt, ds in (("D4", rnd[2]), ("D8", rnd[3])):
                Ls = L(sac, ds) - h
                La = {pol: L(c, ds) for pol, c in C.items()}
                row[f"{op}|{tgt}"] = {"L_sac": Ls, "L": La,
                                      "vs_agn": Ls / max(La[x] for x in AGN_CAL),
                                      "vs_all": Ls / max(La.values())}
        g = min(row[f"awgn_0.1|{t}"]["vs_agn"] for t in ("D4", "D8"))
        q = min(row[f"awgn_0.01|{t}"]["vs_all"] for t in ("D4", "D8"))
        table[lab] = {"s": s, "rule": rule, "order": order, "header": h, "g": g, "q": q, "cells": row}
    pool = [k for k, v in table.items() if v["q"] >= 1] or list(table)
    gmax = max(table[k]["g"] for k in pool)
    near = [k for k in pool if table[k]["g"] > gmax - 0.01]
    best = sorted(near, key=lambda k: (-table[k]["q"], table[k]["header"], table[k]["s"]))[0]
    b = table[best]
    return {"s": b["s"], "rule": b["rule"], "order": b["order"], "header": b["header"], "label": best, "pool": pool,
            "table": table, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def calibrate(a):
    """The six candidates on the calibration frames (draw 0, both operating points), then choose_depth."""
    ev, _ = load_tables(a.ref)
    n_slot = N_SLOT
    gidx = ev["idx"][:U * n_slot]
    bt = json.load(open(a.bler))
    ptab = {op: bt["points"][op]["p"] for op in OPS}
    sim = Sim3(ev, None, SEED_CAL)
    ctx = Ctx(gidx, prep=prep_path("first"))
    f = Path(a.out)
    f.parent.mkdir(parents=True, exist_ok=True)
    res = dict(np.load(f)) if f.exists() else {}
    for op in OPS:
        for s, rule, order in CANDS2:
            lays = [sac_layout(g, ev["t_clip"][n], s, rule, True, order) for n, g in enumerate(gidx)]
            for rho in (0.0,) + LOADS:
                run(ctx, sim, res, f, f"cal|{op}|{label2(s, order)}|{rho:g}", "SAC", "sac", rho, ptab[op], gidx, [0],
                    lays)
    ch = choose_depth(res, dict(np.load(a.reference)), n_slot)
    tmp = Path(str(a.choice) + ".tmp")
    json.dump(ch, open(tmp, "w"), indent=1)
    os.replace(tmp, a.choice)
    log("depth choice:", json.dumps({k: v for k, v in ch.items() if k != "table"}),
        {k: (round(v["g"], 3), round(v["q"], 3), round(v["header"], 4)) for k, v in ch.get("table", {}).items()})


def evaluate(a):
    n_slot = N_SLOT
    draws = list(range(R))
    loads = LOADS
    gidx = np.arange(U * n_slot)
    ev, pc = {}, None
    if a.tables:
        tab = dict(np.load(a.tables))
        assert (tab["idx"][:len(gidx)] == gidx).all()
        ev = {k: tab[k] for k in ("t_clip", "t_dino", "k_clip", "tnn_clip") if k in tab}
        if "t_dino" in tab:
            pc = tab["t_dino"][:U * N_SLOT].mean(0)  # position prior of POS: the evaluation images themselves
    sim = Sim3(ev, pc, SEED_EVAL)
    bt = json.load(open(a.bler))
    ptab = {op: bt["points"][op]["p"] for op in OPS}
    f = Path(a.out)
    f.parent.mkdir(parents=True, exist_ok=True)
    res = dict(np.load(f)) if f.exists() else {}
    res["need"] = np.array([[[sim.need(s, r, rho) for rho in LOADS] for r in range(R)] for s in range(N_SLOT)])
    lays = {}
    ctx = Ctx(gidx, prep=prep_path(a.prep))
    if set(a.pols) & set(SACN_VARIANTS):
        ch2 = json.load(open(a.choice))
        order = ch2.get("order", "cost")
        res["sacn_choice"] = np.array([ch2["s"], 0 if ch2["rule"] == "cheapest" else 1, int(order == "index")])
        log(f"TokYield parameters from {a.choice}: s = {ch2['s']}, {ch2['rule']}, {order} order")
        est = dict(np.load(a.est)) if a.est else {}
        cost = {"SACN": lambda n: ev["t_clip"][n], "SACN-CN": lambda n: ev["tnn_clip"][n],
                "SACN-E": lambda n: est["score_new"][n], "SACN-POS": lambda n: est["pos_prior"]}
        if "SACN-IMP" in a.pols:
            imp = ctx.occlusion(gidx)
            res["imp_cost"] = imp
            cost["SACN-IMP"] = lambda n: imp[n]
        for v in set(a.pols) & set(SACN_VARIANTS):
            lays[v] = [sac_layout(g, cost[v](n), ch2["s"], ch2["rule"], True, order) for n, g in enumerate(gidx)]
    for op in a.ops:
        for pol in a.pols:
            if pol in ("T0", "IL0"):
                run(ctx, sim, res, f, f"{op}|{pol}|0", pol, "tiles" if pol == "T0" else "keyed", 0.0, ptab[op], gidx,
                    draws)
                continue
            if pol in SACN_VARIANTS:
                run(ctx, sim, res, f, f"{op}|{pol}0|0", "SAC", "sac", 0.0, ptab[op], gidx, draws, lays[pol])
                for rho in loads:
                    run(ctx, sim, res, f, f"{op}|{pol}|{rho:g}", "SAC", "sac", rho, ptab[op], gidx, draws, lays[pol])
                continue
            kind = "keyed" if pol.startswith("IL") else "tiles"
            name = pol[3:] if pol in ("IL-PI0", "IL-PI1") else pol
            for rho in loads:
                run(ctx, sim, res, f, f"{op}|{pol}|{rho:g}", name, kind, rho, ptab[op], gidx, draws)
    log("evaluation done:", " ".join(a.pols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calibrate", "eval"])
    ap.add_argument("--ref", default=None, help="calibrate: folder of the cost tables of the first images")
    ap.add_argument("--reference", default=None, help="calibrate: reference curves of sim_base.py")
    ap.add_argument("--choice", default=None, help="depth_choice.json (written by calibrate, read by eval)")
    ap.add_argument("--bler", required=True)
    ap.add_argument("--tables", default=None)
    ap.add_argument("--pols", nargs="*", default=[])
    ap.add_argument("--ops", nargs="*", default=list(OPS))
    ap.add_argument("--prep", default="coco", help="second, third, coco or a prep npz (rows 0..399)")
    ap.add_argument("--est", default=None, help="cost estimator output (score_new, pos_prior)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"calibrate": calibrate, "eval": evaluate}[a.mode](a)


if __name__ == "__main__":
    main()
