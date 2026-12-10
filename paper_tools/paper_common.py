# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Shared loaders of paper_numbers.py and figures.py: the stored results of paper_results/ and the derived analyses of
paper_results/derived/ (written by `python paper_tools/paper_numbers.py --recompute` or by run/12_analysis.sh).

PAPER_RESULTS selects another results folder (for example the outputs of a rerun laid out the same way).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = Path(os.environ.get("PAPER_RESULTS", ROOT / "paper_results"))
DER = RES / "derived"
RHO = np.array([0.0, 0.02, 0.04, 0.08, 0.16, 0.32])
DS, OPS, TG = ("inv2", "coco"), ("awgn_0.1", "awgn_0.01"), ("D4", "D8")


def npz(rel):
    return dict(np.load(RES / rel))


def js(rel):
    return json.load(open(RES / rel))


def derived(name):
    return json.load(open(DER / f"{name}.json"))


def table1_files(ds):
    """Table I draws with TokYield (SACN) as SAC."""
    d = npz(f"table1/{ds}.npz")
    out = {}
    for k, v in d.items():
        f = k.split("|")
        if len(f) > 1 and f[1] in ("SACN", "SACN0"):
            f[1] = f[1].replace("SACN", "SAC")
        out["|".join(f)] = v
    return out


def base_of(pol):
    return f"{pol}0" if pol.startswith("SAC") else ("IL0" if pol.startswith("IL") else "T0")


def curve(d, op, pol, m="dino"):
    """mean damage at the loads 0, 2, 4, 8, 16, 32 %, starting from the floor of the scheme's layout"""
    cols = [d[f"{op}|{base_of(pol)}|0|{m}"]] + [d[f"{op}|{pol}|{r:g}|{m}"] for r in RHO[1:]]
    return np.stack([c.mean((1, 2)) for c in cols], 1).mean(0)


def f2(x):
    return f"{x:.2f}"


def f1(x):
    return f"{x:.1f}"


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}"
