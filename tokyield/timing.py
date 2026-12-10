# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Per-frame times of Table V on the GPU of the job (V100 in the paper): the receiver's repair (4 rounds of
Halton-MaskGIT-L plus one VQ decoding), the cost estimator's 4 masked passes (features.mask_feats with hidden states)
and the exact BS-side costs (48 single-tile repairs, VQ decodings and judge embeddings), in batches of 16 frames and
one frame at a time; on the CPU the sacrificial layout of one frame and the cost-ordered preemption of one mini-slot.

python -m tokyield.timing --prep second --out runs/timing/timing.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import models as Mo
from .context import W_DINO, W_TIP, log
from .cost_tables import prep_path
from .features import mask_feats
from .layout import N_CB, sac_layout, tiles


def gpu_ms(fn, batches):
    """median milliseconds per frame of fn(batch) over the batches after the first (warm-up)"""
    out = []
    for b in batches:
        torch.cuda.synchronize()
        t = time.time()
        fn(b)
        torch.cuda.synchronize()
        out.append((time.time() - t) * 1000 / len(b))
    return float(np.median(out[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="second")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = np.load(prep_path(a.prep))["tokens"][:a.n].astype(np.int64)
    mg = Mo.load_maskgit(W_TIP, half=True)
    vq = Mo.load_vq(W_TIP)
    J = Mo.Judges(W_TIP + "/clip-vit-base-patch32", W_DINO)
    E = F.normalize(vq.quantize.embedding.weight.float(), dim=-1)
    T = tiles()
    rng = np.random.default_rng(0)
    known = np.ones((a.n, tok.shape[1]), bool)
    for n in range(a.n):  # about 10% of the blocks erased, as at the default block error rate
        known[n, T[rng.choice(N_CB, 5, replace=False)].ravel()] = False
    tt = torch.as_tensor(tok, device="cuda")
    kn = torch.as_tensor(known, device="cuda")

    def repair(ix):
        Mo.vq_decode(vq, Mo.complete(mg, tt[ix], kn[ix], rounds=4))

    def estimate(ix):
        mask_feats(mg, E, tt[ix], hidden=True)

    def exact(ix):  # 48 single-tile erasures per frame, repaired, decoded and embedded
        for i in ix:
            k = torch.ones(N_CB, tok.shape[1], dtype=torch.bool, device="cuda")
            for j in range(N_CB):
                k[j, torch.as_tensor(T[j], device="cuda")] = False
            u8 = Mo.vq_decode(vq, Mo.complete(mg, tt[i].expand(N_CB, -1), k, rounds=4))
            J.embed(u8)

    b16 = [np.arange(s, s + 16) for s in range(0, a.n - 15, 16)]
    b1 = [np.array([i]) for i in range(17)]
    res = {"repair_ms_b16": gpu_ms(repair, b16), "repair_ms_b1": gpu_ms(repair, b1),
           "estimator_ms_b16": gpu_ms(estimate, b16), "estimator_ms_b1": gpu_ms(estimate, b1),
           "exact_ms_per_frame": gpu_ms(exact, [np.array([i]) for i in range(6)])}
    log("gpu", res)
    cost = rng.random((200, N_CB))
    t = time.time()
    for n in range(200):
        sac_layout(n, cost[n], 3, "cheapest")
    res["layout_ms_cpu"] = (time.time() - t) * 1000 / 200
    c = rng.random((2000, 4 * 8))
    t = time.time()
    for n in range(2000):
        np.argsort(c[n], kind="stable")[:6]
    res["sort_ms_cpu_per_minislot"] = (time.time() - t) * 1000 / 2000
    res["gpu"] = torch.cuda.get_device_name(0)
    log("all", res)
    tmp = a.out + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
