# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Importance versus repair cost (Section I, "from 2.7 to 4.8 times"): on the first 200 first ImageNetV2 images, the
k = 2, 4, 8 tiles of lowest occlusion importance (IMP) and of lowest BS-side cost (CA) are erased at once and repaired
by Halton-MaskGIT; the ratio of the mean DINOv2 damages IMP / CA is reported for every k.

python -m tokyield.importance_check --ref paper_results/costs/first_images --out runs/validation/importance_check.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .context import METRICS, Ctx, known_from, log
from .layout import cheapest, load_tables, tiles

KS = (2, 4, 8)
N_IMG = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="folder of the cost tables of the first images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_img", type=int, default=N_IMG)
    a = ap.parse_args()
    ev, _ = load_tables(a.ref)
    gidx = ev["idx"]
    ctx = Ctx(gidx)
    imp = ctx.occlusion(gidx)
    T = tiles()
    res = {"n_images": a.n_img, "k": {}}
    for k in KS:
        jobs, tags = [], []
        for n in range(a.n_img):
            i = int(gidx[n])
            for name, s in (("CA", cheapest(ev["t_clip"][n], k)), ("IMP", cheapest(imp[n], k))):
                jobs.append((i, "mg", known_from(T, s)))
                tags.append(name)
        dm = ctx.evaluate(jobs)
        tags = np.array(tags)
        mean = {name: {m: float(dm[m][tags == name].mean()) for m in METRICS} for name in ("CA", "IMP")}
        res["k"][str(k)] = {"mean": mean, "IMP_over_CA": mean["IMP"]["dino"] / mean["CA"]["dino"]}
        log(f"k = {k}: IMP / CA = {res['k'][str(k)]['IMP_over_CA']:.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
