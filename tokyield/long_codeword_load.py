# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Long-codeword baseline LC (Table I), CPU part: the supported URLLC load of LC from the block error rate curves and
the damages of lost codewords (long_codeword.py), with the demands of Table I (sim_main.Sim3, seed 20261107, 100 slots
x 2 draws), against TokYield of Table I (paired bootstrap over the slots).

Erased fraction of the coded bits of every codeword under the demand of a mini-slot:
  exact  the receiver knows the preempted coded bits (row "LC, exact erasure")
  set1   the users erase the soft bits that the NR preemption indication marks at its finest granularity in frequency
         (half of the band: users 0, 1 or users 2, 3; the whole band when the demand exceeds half of the mini-slot's
         blocks; row LC)
The load grid has steps of 0.25 %; C = 1, 2, 3 codewords per frame, the best C is reported (L_LC_best).

python -m tokyield.long_codeword_load --bler paper_results/lc/lc_bler.json --fail paper_results/lc/lc_fail.npz \
    --table1 paper_results/table1 --choice paper_results/calibration/depth_choice.json --out runs/lc/lc_load.json
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .analysis import slot_curve, supported
from .layout import boot_idx, ci
from .sim_base import PER, U
from .sim_main import N_SLOT, R, SEED_EVAL, Sim3

OPS = ("awgn_0.1", "awgn_0.01")
MODELS = ("exact", "set1")
CS = (1, 2, 3)
FINE = np.round(np.arange(0, 0.3201, 0.0025), 4)
RHO = np.array([0.0, 0.02, 0.04, 0.08, 0.16, 0.32])


def ms_of(C):
    return [list(range(6 * c // C, 6 * (c + 1) // C)) for c in range(C)]


def fractions(need, model, C, s):
    """(U, C) fraction of the coded bits of every codeword that is erased."""
    ms = ms_of(C)
    if model == "exact":
        f = [sum(need[t] for t in m) / (U * PER * len(m)) for m in ms]
        return np.tile(np.array(f), (U, 1))
    marked = np.zeros((U, 6), bool)
    acc = np.zeros(U)
    for t, nd in enumerate(need):
        if nd == 0:
            continue
        if nd > U * PER // 2:
            marked[:, t] = True
            acc += 1
            continue
        h0, h1 = acc[:2].max(), acc[2:].max()
        h = 0 if h0 < h1 else 1 if h1 < h0 else (s + t) % 2
        us = [0, 1] if h == 0 else [2, 3]
        marked[us, t] = True
        acc[us] += 1
    return np.stack([marked[:, m].mean(1) for m in ms], 1)


def curve_fn(cv):
    f = np.array(cv.get("f_all", cv["f"]))
    p = np.array(cv.get("p_all", cv["p"]))
    p = np.maximum.accumulate(p)  # non-decreasing in f
    return lambda x: np.interp(x, f, p, right=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bler", required=True)
    ap.add_argument("--fail", required=True)
    ap.add_argument("--table1", required=True, help="folder with inv2.npz and coco.npz of Table I")
    ap.add_argument("--choice", required=True, help="depth_choice.json (bitmap share h)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bl = json.load(open(a.bler))["curves"]
    fl = dict(np.load(a.fail))
    h = json.load(open(a.choice))["header"]
    sim = Sim3({}, None, SEED_EVAL)
    frac = {}
    needs = [[[sim.need(s, r, rho) for rho in FINE] for r in range(R)] for s in range(N_SLOT)]
    for model in MODELS:
        for C in CS:
            frac[(model, C)] = np.array([[[fractions(needs[s][r][k], model, C, s) for k in range(len(FINE))]
                                          for r in range(R)] for s in range(N_SLOT)])  # (S, R, L, U, C)
    out = {"fine_step": 0.0025, "cells": {}}
    I = boot_idx(N_SLOT)
    for ds in ("inv2", "coco"):
        d = dict(np.load(Path(a.table1) / f"{ds}.npz"))
        for op in OPS:
            cols = [d[f"{op}|SACN0|0|dino"]] + [d[f"{op}|SACN|{r:g}|dino"] for r in RHO[1:]]
            ty = np.stack([c.mean((1, 2)) for c in cols], 1)
            rnd = slot_curve(d, op, "RND", "dino")
            ty_b = np.stack([ty[I[b]].mean(0) for b in range(len(I))])
            rnd_b = np.stack([rnd[I[b]].mean(0) for b in range(len(I))])
            ty_f, rnd_f = ty.mean(0)[None], rnd.mean(0)[None]
            for model in MODELS:
                cv = {C: curve_fn(bl[f"C{C}|{op}|erase"]) for C in CS}
                slot = {}
                for C in CS:
                    pf = cv[C](frac[(model, C)])  # (S, R, L, U, C) failure probabilities
                    dmg = np.zeros(pf.shape[:4])
                    for k in range(1, C + 1):
                        for sub in itertools.combinations(range(C), k):
                            pr = np.prod([pf[..., c] if c in sub else 1 - pf[..., c] for c in range(C)], 0)
                            dv = fl[f"{ds}|C{C}|{''.join(map(str, sub))}|dino"][:N_SLOT * U].reshape(N_SLOT, 1, 1, U)
                            dmg += pr * dv
                    slot[C] = dmg.mean((1, 3))  # (S, L)
                for tgt, col in (("D4", 2), ("D8", 3)):
                    ds_f, ds_b = rnd_f[:, col], rnd_b[:, col]
                    Lty_f = supported(ty_f, ds_f)[0][0] - h
                    Lty_b = supported(ty_b, ds_b)[0] - h
                    cell = {"L_TY": float(Lty_f), "dstar": float(ds_f[0])}

                    def fine_L(y, dst):
                        ex = y > dst[:, None]
                        has = ex.any(1)
                        j = np.where(has, ex.argmax(1), len(FINE) - 1)
                        L = np.full(len(y), FINE[-1])
                        for b in np.where(has)[0]:
                            jj = j[b]
                            L[b] = 0.0 if jj == 0 else FINE[jj - 1] + (dst[b] - y[b, jj - 1]) / (y[b, jj] - y[b, jj - 1]) * (FINE[jj] - FINE[jj - 1])
                        return L, ~has
                    best = None
                    for C in CS:
                        yf = slot[C].mean(0)[None]
                        yb = np.stack([slot[C][I[b]].mean(0) for b in range(len(I))])
                        Lf, cens = fine_L(yf, ds_f)
                        Lb, _ = fine_L(yb, ds_b)
                        grid = [list(FINE).index(x) for x in RHO]
                        Lg = supported(yf[:, grid], ds_f)[0][0]
                        cell[f"C{C}"] = {"L_fine": float(Lf[0]), "censored": bool(cens[0]), "L_grid": float(Lg),
                                         "r": float(Lty_f / Lf[0]) if Lf[0] > 0 else float("inf"),
                                         "r_ci": ci(np.where(Lb > 0, Lty_b / np.maximum(Lb, 1e-9), 1e9)),
                                         "floor": float(yf[0, 0]), "curve_grid": yf[0, grid].tolist()}
                        if best is None or Lf[0] > cell[f"C{best}"]["L_fine"]:
                            best = C
                    cell["best_C"] = best
                    cell["r_best"] = cell[f"C{best}"]["r"]
                    cell["L_LC_best"] = cell[f"C{best}"]["L_fine"]
                    out["cells"][f"{ds}|{op}|{tgt}|{model}"] = cell
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{'cell':34s} {'L_TY':>6s} {'C1':>6s} {'C2':>6s} {'C3':>6s} best  r")
    for k, c in out["cells"].items():
        print(f"{k:34s} {100 * c['L_TY']:6.2f} " + " ".join(f"{100 * c[f'C{C}']['L_fine']:6.2f}" for C in CS)
              + f"  C{c['best_C']}  {c['r_best']:.2f}")


if __name__ == "__main__":
    main()
