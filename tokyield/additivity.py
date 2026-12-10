# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Additive prediction (19) under load (Section V-B, "within 3 % and 2 %"), CPU only: the preempted and failed code
blocks of the Table I draws (ImageNetV2, p0 = 10 %) are replayed without repair, and the predicted damage (sacrificial
and spatial blocks cost their tile's repair cost, interleaved blocks their own, TokYield's interleaved blocks the
interleaved costs scaled by the share of the repair cost outside the sacrificial tiles, as Fig. 3(b)) is compared with
the measured damage of the Table I file.

python -m tokyield.additivity --results paper_results --out paper_results/derived/additivity.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .layout import N_CB, sac_layout
from .sim_base import U
from .sim_main import N_SLOT, R, SEED_EVAL, Sim3


def kill_sets(sim, pol, s, r, rho, lays, p):
    if rho == 0:
        return np.zeros((U, N_CB), bool), np.zeros((U, N_CB))
    if pol == "SAC":
        return sim.sac(s, r, rho, lays[U * s:U * s + U]), np.zeros((U, N_CB))
    kill, eps, _ = sim.decide(pol, s, r, rho, p, ("mg",) * U)
    return kill, eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="paper_results")
    ap.add_argument("--op", default="awgn_0.1")
    ap.add_argument("--out", default="paper_results/derived/additivity.json")
    a = ap.parse_args()
    Rr = Path(a.results)
    tab = dict(np.load(Rr / "costs" / "tables_inv2_second.npz"))
    d = dict(np.load(Rr / "table1" / "inv2.npz"))
    ch = json.load(open(Rr / "calibration" / "depth_choice.json"))
    gidx = np.arange(U * N_SLOT)
    ev = {k: tab[k] for k in ("t_clip", "t_dino", "k_clip") if k in tab}
    pc = tab["t_dino"][:U * N_SLOT].mean(0)
    sim = Sim3(ev, pc, SEED_EVAL)
    p = json.load(open(Rr / "link" / "bler_punctured.json"))["points"][a.op]["p"]
    tdino, kdino = tab["t_dino"], tab["k_dino"]
    lays = [sac_layout(int(g), ev["t_clip"][n], ch["s"], ch["rule"], True, ch["order"]) for n, g in enumerate(gidx)]
    out = {"op": a.op, "s": ch["s"], "additive": {}}
    rows = []
    for n in range(len(gidx)):
        P, sac, _ = lays[n]
        # tile number of every sacrificial block: its 12 tokens form one 3 x 4 tile
        tile = np.full(N_CB, -1)
        for b in np.where(sac)[0]:
            tok = P[b][0]
            tile[b] = (tok // 24) // 3 * 6 + (tok % 24) // 4
        sel = tile[sac]
        cost_in = tdino[n][sel].sum()
        share = 1 - cost_in / tdino[n].sum()
        il_cost = kdino[n].sum() * share / (N_CB - sac.sum())
        rows.append((tile, il_cost))
    for pol in ("IL-RND", "IL-CA", "CA", "RND", "SAC"):
        key_pol = "SACN" if pol == "SAC" else pol
        res = {}
        for rho in (0.16, 0.32, 0.08):
            pred = []
            for s in range(N_SLOT):
                for r in range(R):
                    kill, eps = kill_sets(sim, pol, s, r, rho, lays, p)
                    er = sim.erased(s, r, kill, eps, p)
                    for u in range(U):
                        n = U * s + u
                        if pol == "SAC":
                            tile, il_cost = rows[n]
                            e = er[u]
                            v = tdino[n][tile[e & (tile >= 0)]].sum() + il_cost * (e & (tile < 0)).sum()
                        elif pol.startswith("IL"):
                            v = kdino[n][er[u]].sum()
                        else:
                            v = tdino[n][er[u]].sum()
                        pred.append(v)
            mk = f"{a.op}|{key_pol}|{rho:g}|dino"
            if mk in d:
                meas = d[mk].reshape(-1)
                res[f"{rho:g}"] = {"pred": float(np.mean(pred)), "meas": float(np.mean(meas)),
                                   "ratio": float(np.mean(meas) / np.mean(pred))}
        out["additive"][pol] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
