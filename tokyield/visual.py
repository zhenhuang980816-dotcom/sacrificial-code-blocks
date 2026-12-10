# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Visual examples of Fig. 8: for chosen frames of the main evaluation (second ImageNetV2 images, the draws of
sim_main.py eval), the error-free decoding and the repaired decodings under RND, IL-RND, CA and TokYield (SAC) at one
load and operating point, with the failed blocks, the TokYield layout and the DINOv2 damages; PNGs plus one npz.

python -m tokyield.visual --prep second --tables paper_results/costs/tables_inv2_second.npz \
    --choice paper_results/calibration/depth_choice.json --bler paper_results/link/bler_punctured.json \
    --rows 51 --rho 0.16 --op awgn_0.1 --out runs/visual
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import models as Mo
from .context import Ctx, known_from, log
from .cost_tables import prep_path
from .layout import N_CB, keyed, sac_layout, tiles
from .sim_base import U
from .sim_main import SEED_EVAL, Sim3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="second")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--choice", required=True)
    ap.add_argument("--bler", required=True)
    ap.add_argument("--rows", type=int, nargs="+", required=True)
    ap.add_argument("--rho", type=float, default=0.16)
    ap.add_argument("--op", default="awgn_0.1")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tab = dict(np.load(a.tables))
    ev = {k: tab[k] for k in ("t_clip", "t_dino", "k_clip")}
    pc = tab["t_dino"][:400].mean(0)
    sim = Sim3(ev, pc, SEED_EVAL)
    p = json.load(open(a.bler))["points"][a.op]["p"]
    ch = json.load(open(a.choice))
    rows = sorted(set(a.rows))
    slots = sorted({i // U for i in rows})
    gidx = np.arange(4 * (max(slots) + 1))
    ctx = Ctx(gidx, prep=prep_path(a.prep))
    T = tiles()
    res = {"rows": np.array(rows), "rho": np.array(a.rho)}
    for s in slots:
        lays = [sac_layout(4 * s + u, ev["t_clip"][4 * s + u], ch["s"], ch["rule"], True, ch.get("order", "cost"))
                for u in range(U)]
        dec = {}
        for pol in ("RND", "IL-RND", "CA", "SAC"):
            if pol == "SAC":
                kill = sim.sac(s, a.draw, a.rho, lays)
            else:
                kill, eps, _ = sim.decide(pol, s, a.draw, a.rho, p, ("mg",) * U)
            dec[pol] = (kill, sim.erased(s, a.draw, kill, np.zeros((U, N_CB)), p))
        for u in range(U):
            i = 4 * s + u
            if i not in rows:
                continue
            tok = torch.as_tensor(ctx.tok[[i]], device="cuda")
            ref = Mo.vq_decode(ctx.vq, tok)
            Image.fromarray(ref[0].cpu().numpy()).save(out / f"img{i}_clean.png")
            res[f"{i}|cost_clip"], res[f"{i}|cost_dino"] = ev["t_clip"][i], ev["t_dino"][i]
            res[f"{i}|sac"] = lays[u][1]
            res[f"{i}|sac_tiles"] = np.array([np.where((T == lays[u][0][b][0]).any(1))[0][0] for b in np.where(lays[u][1])[0]])
            for pol, (kill, er) in dec.items():
                P = lays[u][0] if pol == "SAC" else (keyed(i) if pol.startswith("IL") else T)
                kn = known_from(P, np.where(er[u])[0])
                rx = Mo.complete(ctx.mg, tok, torch.as_tensor(kn[None], device="cuda"), rounds=ctx.rounds)
                img = Mo.vq_decode(ctx.vq, rx)
                dm = ctx.J.damage(img, ctx.ref_batch(np.array([i])))
                Image.fromarray(img[0].cpu().numpy()).save(out / f"img{i}_{pol}.png")
                res[f"{i}|{pol}|killed"], res[f"{i}|{pol}|erased"] = kill[u], er[u]
                res[f"{i}|{pol}|known"] = kn
                res[f"{i}|{pol}|dino"] = np.array(float(dm["dino"][0]))
                log(f"row {i} {pol}: killed {int(kill[u].sum())} erased {int(er[u].sum())} dino {float(dm['dino'][0]):.4f}")
    np.savez(out / "visual.npz", **res)
    log("visual examples done")


if __name__ == "__main__":
    main()
