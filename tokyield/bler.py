# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Block error rates of the code blocks (one GPU). Every code block carries K = 184 information bits (12 tokens of 14
bits plus a 16-bit CRC), coded by the rate-1/2 IRA code of ldpc.py (N = 368 coded bits, QPSK); CRC detection is ideal.

  points     the block error rate on AWGN over Es/N0 from -4 to 7 dB, the Es/N0 of the operating points with block
             error rates of 30, 10, 3, 1 and 0.3 % (awgn_*), and the mean Es/N0 at which the average block error rate
             under Rayleigh-distributed power gains is 30, 10 and 3 % (bf_*; this sets gamma-bar of the frequency-
             selective fading of Section II-B, whose per-block power gains are exponentially distributed)
  punctured  the block error rate p(eps) when a fraction eps = j / 32 of the coded bits of a block is lost (LLR 0,
             uniform positions), at the AWGN operating points of 10 % and 1 %; PRP and IL-PRP spread the URLLC
             resources over many blocks with it, and CA-ORC may choose this option (sim_base.Sim.decide)

The block error rates are Monte Carlo estimates; the stored files of paper_results/link were made with the same
functions and seeds, but the curve of `points` was drawn after other code lengths with the same generator, so a rerun
gives statistically equal, not identical, values.

python -m tokyield.bler points --out runs/link/bler_points.json
python -m tokyield.bler punctured --ref_bler runs/link/bler_points.json --out runs/link/bler_punctured.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .channel import llr, modulate
from .ldpc import IRACode

K, N = 184, 368
POINTS = ("awgn_0.1", "awgn_0.01")


@torch.no_grad()
def bler(code, snr_db, n, gen, erase_frac, bs=4000, iters=50):
    fails = 0
    sigma2 = 10 ** (-snr_db / 10)
    ne = int(round(erase_frac * N))
    for i in range(0, n, bs):
        b = min(bs, n - i)
        u = torch.randint(0, 2, (b, K), generator=gen, device=gen.device)
        c = code.encode(u)
        x = modulate(c, "qpsk")
        y = x + torch.randn(x.shape, generator=gen, device=x.device) * sigma2 ** 0.5
        L = llr(y, sigma2, "qpsk")
        if ne > 0:
            idx = torch.rand(L.shape, generator=gen, device=L.device).argsort(1)[:, :ne]
            L.scatter_(1, idx, 0.0)
        app = code.decode(L, iters=iters)
        fails += int(((app[:, :K] < 0).long() != u).any(1).sum())
    return fails / n


def interp_snr(snrs, bl, target):
    """Es/N0 (dB) at which a decreasing block error curve crosses `target` (log-linear interpolation)."""
    lb = np.log10(np.clip(bl, 1e-6, 1))
    for i in range(len(snrs) - 1):
        if bl[i] >= target > bl[i + 1]:
            t = (math.log10(target) - lb[i]) / (lb[i + 1] - lb[i])
            return float(snrs[i] + t * (snrs[i + 1] - snrs[i]))
    return None


def awgn_at_scalar(snrs, bl, s):
    lb = np.log10(np.clip(bl, 1e-7, 1))
    if s <= snrs[0]:
        return float(bl[0])
    if s >= snrs[-1]:  # beyond the grid: continue the last slope, never above the last value
        slope = (lb[-1] - lb[-3]) / (snrs[-1] - snrs[-3])
        return float(min(bl[-1], 10 ** (lb[-1] + slope * (s - snrs[-1]))))
    return float(10 ** np.interp(s, snrs, lb))


def block_fading(snrs, bl, mean_db, n_q=4000):
    """E_g[BLER_awgn(mean + 10 log10 g)], g ~ Exp(1), by quantiles of g."""
    g = -np.log1p(-(np.arange(n_q) + 0.5) / n_q)
    return float(np.mean([awgn_at_scalar(snrs, bl, mean_db + 10 * math.log10(x)) for x in g]))


def run_points(a):
    gen = torch.Generator(device="cuda").manual_seed(20261104)
    code = IRACode(K, seed=0, device="cuda")
    snrs = np.round(np.arange(-4.0, 7.01, 0.25), 2)
    bl = []
    for s in snrs:
        bl.append(bler(code, float(s), a.n_blocks, gen, 0.0) if (not bl or bl[-1] > 0) else 0.0)
        print(f"Es/N0 {s:.2f} dB: {bl[-1]:.5f}", flush=True)
    bl = np.array(bl)
    ops = {}
    for t in (0.3, 0.1, 0.03, 0.01, 0.003):
        s = interp_snr(snrs, bl, t)
        if s is not None:
            ops[f"awgn_{t:g}"] = {"snr": s, "p": {str(N): awgn_at_scalar(snrs, bl, s)}}
    grid = np.arange(-2.0, 40.0, 0.05)
    bf = np.array([block_fading(snrs, bl, s) for s in grid])
    for t in (0.3, 0.1, 0.03):
        s = interp_snr(grid, bf, t)
        if s is not None:
            ops[f"bf_{t:g}"] = {"snr": s, "p": {str(N): block_fading(snrs, bl, s)}}
    res = {"K": K, "snrs": snrs.tolist(), "bler": {str(N): bl.tolist()}, "ops": ops, "n_blocks": a.n_blocks}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in ops.items():
        print(k, round(v["snr"], 3), round(v["p"][str(N)], 4), flush=True)


def run_punctured(a):
    ops = json.load(open(a.ref_bler))["ops"]
    gen = torch.Generator(device="cuda").manual_seed(20261105)
    code = IRACode(K, seed=0, device="cuda")
    eps = [j / 32 for j in range(33)]
    res = {"K": K, "N": N, "eps": eps, "n_blocks": a.n_blocks, "points": {}}
    t0 = time.time()
    for pt in POINTS:
        snr = ops[pt]["snr"]
        raw = []
        for e in eps:
            raw.append(bler(code, snr, a.n_blocks, gen, e) if (not raw or raw[-1] < 1.0) else 1.0)
            print(f"{pt} snr {snr:.3f} eps {e:.4f}: {raw[-1]:.5f}", flush=True)
        res["points"][pt] = {"snr": snr, "p_raw": raw, "p": np.maximum.accumulate(raw).tolist()}
    res["seconds"] = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("done", round(res["seconds"]), "s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["points", "punctured"])
    ap.add_argument("--ref_bler", default=None, help="punctured: the output of `points`")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_blocks", type=int, default=20000)
    a = ap.parse_args()
    (run_points if a.mode == "points" else run_punctured)(a)


if __name__ == "__main__":
    main()
