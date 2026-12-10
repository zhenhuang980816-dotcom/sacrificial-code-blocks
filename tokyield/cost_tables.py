# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Single-block repair costs (6) and BS-side costs (7): for every image and every code block of the spatial layout
(t_*) and of the interleaved layout (k_*), erase that block alone, repair with Halton-MaskGIT and measure the damage
against the error-free decoding (DINOv2: the repair cost; CLIP: the BS-side cost; LPIPS); with --nn also the spatial
layout under nearest-neighbor copying (tnn_*). Saved atomically after each layout.

python -m tokyield.cost_tables --prep second --n 400 --nn --out runs/costs/tables_inv2_second.npz
python -m tokyield.cost_tables --prep coco --n 400 --out runs/costs/tables_coco.npz
python -m tokyield.cost_tables --prep third --n 400 --nn --no_k --out runs/costs/tables_inv2_third.npz
python -m tokyield.cost_tables --prep first --idx 0 2 4 ... 998 --out runs/costs/first_images/first_even.npz
"""
import argparse
import os
from pathlib import Path

import numpy as np

from .context import METRICS, PREP, PREP_COCO, PREP_SECOND, PREP_THIRD, Ctx, known_from, log
from .layout import N_CB, keyed, tiles

CHUNK = 50


def prep_path(name):
    return {"coco": PREP_COCO, "first": PREP, "second": PREP_SECOND, "third": PREP_THIRD}.get(name, name)


def save(out, res):
    tmp = Path(str(out) + ".tmp.npz")
    np.savez(tmp, **res)
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True, help="first, second, third, coco or a prep npz path")
    ap.add_argument("--n", type=int, default=None, help="rows 0..n-1 of the prep file")
    ap.add_argument("--idx", type=int, nargs="*", default=None)
    ap.add_argument("--nn", action="store_true", help="also the nearest-neighbor copying tables (tnn_*)")
    ap.add_argument("--no_k", action="store_true", help="skip the interleaved-layout tables (k_*)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    idx = np.arange(a.n) if a.idx is None else np.array(a.idx)
    ctx = Ctx(idx, prep=prep_path(a.prep))
    T = tiles()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = dict(np.load(out)) if out.exists() else {}
    if "idx" in res:
        assert (res["idx"] == idx).all()
    res["idx"] = idx
    lays = [("t", "mg", lambda i: T)] + ([] if a.no_k else [("k", "mg", keyed)]) + \
        ([("tnn", "nn", lambda i: T)] if a.nn else [])
    for key, rx, lay in lays:
        if res.get(f"{key}_done", 0) == len(idx):
            continue
        acc = {m: np.zeros((len(idx), N_CB)) for m in METRICS}
        for c in range(0, len(idx), CHUNK):
            sub = idx[c:c + CHUNK]
            jobs = [(int(i), rx, known_from(lay(i), [j])) for i in sub for j in range(N_CB)]
            dm = ctx.evaluate(jobs)
            for m in METRICS:
                acc[m][c:c + len(sub)] = dm[m].reshape(len(sub), N_CB)
            log(f"{key} tables: {c + len(sub)} / {len(idx)} images, repairs so far {ctx.n_eval}")
        res.update({f"{key}_{m}": v for m, v in acc.items()})
        res[f"{key}_done"] = len(idx)
        save(out, res)
    log("tables done")


if __name__ == "__main__":
    main()
