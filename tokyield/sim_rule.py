# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Rule (17) on AWGN (Section V-B, "within 2 %"): TokYield with the n_t blocks of lowest block cost among all blocks of
the mini-slot, i.e. (16) without the constraint that the sacrificial blocks go first. Same images, draws (seed
20261107), layouts (depth_choice.json: s = 3, index order), operating points and loads as Table I (sim_main.py eval).

Keys: op|SACN0|0 (floor), op|SACN|rho (rule (16), equal to the Table I files) and op|SACU|rho (rule (17)).

python -m tokyield.sim_rule --prep second --tables paper_results/costs/tables_inv2_second.npz --out runs/rule/e2_inv2.npz
python -m tokyield.sim_rule --prep coco --tables paper_results/costs/tables_coco.npz --out runs/rule/e2_coco.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .context import Ctx, log
from .cost_tables import prep_path
from .layout import N_CB, sac_layout
from .sim_base import LOADS, OPS, PER, U
from .sim_main import N_SLOT, R, SEED_EVAL, Sim3, run


class Sim3U(Sim3):
    def sac(self, s, r, rho, lay):
        """Rule (17) with the block costs of the layout: the nd cheapest blocks of the mini-slot."""
        kill = np.zeros((U, N_CB), bool)
        for t, nd in enumerate(self.need(s, r, rho)):
            if nd == 0:
                continue
            C = [(u, j) for u in range(U) for j in range(PER * t, PER * t + PER)]
            for x in sorted(C, key=lambda x: (lay[x[0]][2][x[1]], x))[:nd]:
                kill[x] = True
        return kill


def layouts(tab, n, choice):
    ch = json.load(open(choice))
    return [sac_layout(g, tab["t_clip"][g], ch["s"], ch["rule"], True, ch.get("order", "cost")) for g in range(n)], ch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True, help="second, coco or a prep npz")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--bler", default="paper_results/link/bler_punctured.json")
    ap.add_argument("--choice", default="paper_results/calibration/depth_choice.json")
    ap.add_argument("--rules", nargs="*", default=["SACN", "SACU"])
    ap.add_argument("--loads", type=float, nargs="*", default=list(LOADS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n_slot = N_SLOT
    draws = list(range(R))
    gidx = np.arange(U * n_slot)
    tab = dict(np.load(a.tables))
    assert (tab["idx"][:len(gidx)] == gidx).all()
    lays, ch = layouts(tab, len(gidx), a.choice)
    log(f"rule (17) on {a.prep}: s = {ch['s']}, {ch['rule']}, {ch.get('order')} order")
    sims = {"SACN": Sim3({}, None, SEED_EVAL), "SACU": Sim3U({}, None, SEED_EVAL)}
    bt = json.load(open(a.bler))
    ptab = {op: bt["points"][op]["p"] for op in OPS}
    f = Path(a.out)
    f.parent.mkdir(parents=True, exist_ok=True)
    res = dict(np.load(f)) if f.exists() else {}
    ctx = Ctx(gidx, prep=prep_path(a.prep))
    for op in OPS:
        run(ctx, sims["SACN"], res, f, f"{op}|SACN0|0", "SAC", "sac", 0.0, ptab[op], gidx, draws, lays)
        for rho in a.loads:
            for rule in a.rules:
                run(ctx, sims[rule], res, f, f"{op}|{rule}|{rho:g}", "SAC", "sac", rho, ptab[op], gidx, draws, lays)
    log(f"rule (17) on {a.prep} done")


if __name__ == "__main__":
    main()
