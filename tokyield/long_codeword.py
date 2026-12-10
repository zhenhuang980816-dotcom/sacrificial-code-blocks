# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Long-codeword baseline LC (Section V-A), GPU part.

The 48 code blocks of a frame take 48 x 368 = 17664 coded bits (8832 QPSK resource elements). LC carries the same 8064
information bits in C codewords of the same resources (C = 1, 2, 3), each with a 24-bit CRC: the IRA code of ldpc.py
(dv = 3) with K = 8064 / C + 24 and N = 17664 / C (rate 0.458 for C = 1). Ideal bit interleaving inside a codeword,
so the preempted coded bits are uniform positions; the receiver knows them (LLR 0). CRC detection is ideal.

  bler  block error rate against the fraction f of erased coded bits at the Es/N0 of the two AWGN operating points of
        the code blocks (bler_points.json awgn_0.1, awgn_0.01). --pilot: f = 0, 0.01, ... (2000 codewords per point);
        --refine PILOT.json: 0.005 steps over each transition, 10000 codewords per point
  fail  damage of a frame whose codeword subsets are lost (codeword c holds the raster tokens [576 c / C,
        576 (c + 1) / C)), Halton-MaskGIT repair, both data sets (rows 0..399)

python -m tokyield.long_codeword bler --ref_bler paper_results/link/bler_points.json --pilot --out runs/lc/lc_bler_pilot.json
python -m tokyield.long_codeword bler --ref_bler paper_results/link/bler_points.json --refine runs/lc/lc_bler_pilot.json \
    --out runs/lc/lc_bler.json
python -m tokyield.long_codeword fail --out runs/lc/lc_fail.npz
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from .channel import llr, modulate
from .ldpc import IRACode

INFO = 48 * 168
CRC = 24
NBITS = 48 * 368
POINTS = ("awgn_0.1", "awgn_0.01")
MODELS = ("erase",)
CS = (1, 2, 3)
GRID = {"erase": np.round(np.arange(0, 0.7001, 0.01), 4)}
ITERS = 100


def dims(C):
    K = INFO // C + CRC
    return K, NBITS // C - K


@torch.no_grad()
def bler(code, snr_db, n, gen, frac, model, bs, iters=ITERS):
    fails = 0
    sigma2 = 10 ** (-snr_db / 10)
    ne = int(round(frac * code.N))
    for i in range(0, n, bs):
        b = min(bs, n - i)
        u = torch.randint(0, 2, (b, code.K), generator=gen, device=gen.device)
        x = modulate(code.encode(u), "qpsk")
        idx = torch.rand(x.shape, generator=gen, device=x.device).argsort(1)[:, :ne] if ne > 0 else None
        y = x + torch.randn(x.shape, generator=gen, device=x.device) * sigma2 ** 0.5
        L = llr(y, sigma2, "qpsk")
        if model == "erase" and ne > 0:
            L.scatter_(1, idx, 0.0)
        app = code.decode(L, iters=iters)
        fails += int(((app[:, :code.K] < 0).long() != u).any(1).sum())
    return fails / n


def refine_grid(fr, p, step=0.005, pad=0.02):
    """0.005-step points from the last zero before the transition (minus pad) to the first 1 after it."""
    fr, p = np.asarray(fr), np.asarray(p)
    nz = np.where(p > 0)[0]
    if len(nz) == 0:
        return []
    lo = max(0.0, fr[nz[0] - 1] - pad) if nz[0] > 0 else 0.0
    one = np.where(p >= 1)[0]
    hi = fr[one[0]] if len(one) else fr[-1]
    return [float(x) for x in np.round(np.arange(lo, hi + 1e-9, step), 4)]


def run_bler(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ops = json.load(open(a.ref_bler))["ops"]
    pilot = json.load(open(a.refine)) if a.refine else None
    out = Path(a.out)
    res = json.load(open(out)) if out.exists() else {"iters": ITERS, "curves": {}}
    t0 = time.time()
    for C in a.cs:
        K, M = dims(C)
        code = IRACode(K, seed=0, device=dev, M=M)
        bs = {1: 1000, 2: 2000, 3: 3000}[C] if dev == "cuda" else 8
        for si, pt in enumerate(POINTS):
            snr = ops[pt]["snr"]
            for mi, model in enumerate(MODELS):
                key = f"C{C}|{pt}|{model}"
                if key in res["curves"] and res["curves"][key].get("done"):
                    continue
                gen = torch.Generator(device=dev).manual_seed(20261111 + 1000 * C + 10 * si + mi + (500000 if pilot else 0))
                if pilot:
                    pc = pilot["curves"][key]
                    fr = refine_grid(pc["f"], pc["p"])
                    n = a.n or 10000
                else:
                    fr = [float(x) for x in GRID[model]]
                    n = a.n or 2000
                ps, run1 = [], 0
                for f in fr:
                    if run1 >= 2:
                        ps.append(1.0)
                        continue
                    tt = time.time()
                    ps.append(bler(code, snr, n, gen, f, model, bs))
                    run1 = run1 + 1 if ps[-1] >= 1.0 else 0
                    print(f"{key} snr {snr:.3f} f {f:.3f} n {n}: {ps[-1]:.5f} ({time.time() - tt:.1f} s)", flush=True)
                cur = {"K": K, "N": K + M, "snr": snr, "n": n, "f": fr, "p": ps, "done": True}
                if pilot:  # pilot points outside the refined range are kept
                    pc = pilot["curves"][key]
                    allf = sorted(set(pc["f"]) | set(fr))
                    mp = dict(zip(pc["f"], pc["p"]))
                    mp.update(dict(zip(fr, ps)))
                    cur["f_all"], cur["p_all"] = allf, [mp[x] for x in allf]
                res["curves"][key] = cur
                res["seconds"] = time.time() - t0
                tmp = Path(str(out) + ".tmp")
                out.parent.mkdir(parents=True, exist_ok=True)
                json.dump(res, open(tmp, "w"), indent=1)
                tmp.replace(out)
    print("bler done", round(time.time() - t0), "s", flush=True)


def run_fail(a):
    from .context import METRICS, PREP_COCO, PREP_SECOND, Ctx, log
    out = Path(a.out)
    res = dict(np.load(out)) if out.exists() else {}
    for name, prep in (("inv2", PREP_SECOND), ("coco", PREP_COCO)):
        gidx = np.arange(a.n_img)
        ctx = Ctx(gidx, prep=prep)
        for C in CS:
            for k in range(1, C + 1):
                for sub in itertools.combinations(range(C), k):
                    key = f"{name}|C{C}|{''.join(map(str, sub))}"
                    if f"{key}|dino" in res:
                        continue
                    kn = np.ones(576, bool)
                    for c in sub:
                        kn[576 * c // C:576 * (c + 1) // C] = False
                    dm = ctx.evaluate([(int(g), "mg", kn) for g in gidx])
                    for m in METRICS:
                        res[f"{key}|{m}"] = dm[m]
                    tmp = Path(str(out) + ".tmp.npz")
                    np.savez(tmp, **res)
                    tmp.replace(out)
                    log(f"{key}: dino {dm['dino'].mean():.4f}, repairs {ctx.n_eval}")
        del ctx
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bler", "fail"])
    ap.add_argument("--ref_bler", default="paper_results/link/bler_points.json")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--refine", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--cs", type=int, nargs="*", default=list(CS))
    ap.add_argument("--n_img", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"bler": run_bler, "fail": run_fail}[a.mode](a)


if __name__ == "__main__":
    main()
