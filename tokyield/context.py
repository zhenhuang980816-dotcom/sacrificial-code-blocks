# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""GPU context of the simulations: the tokens of a prepared image set, LlamaGen VQ-16 decoding, Halton-MaskGIT-L-384
repair (unconditional, 4 rounds, fp16) or nearest-neighbor copying, and the judges (DINOv2-S, CLIP ViT-B/32,
LPIPS-AlexNet). A cached evaluation of (image, receiver, erased token mask) jobs returns the damages (5), and the
occlusion importance of every tile gives the costs of IMP.

Folders (environment variables, relative to the working directory unless absolute):
  TOKYIELD_WEIGHTS  vq_ds16_c2i.pt, ImageNet_384_large.pth, clip-vit-base-patch32/, dinov2-small/ (default weights)
  TOKYIELD_WORK     prep/<set>.npz written by prepare.py (default work)
"""
import os
import time

import numpy as np
import torch

from . import models as Mo
from .layout import N_CB, N_TOK, tiles

WORK = os.environ.get("TOKYIELD_WORK", "work")
W_TIP = os.environ.get("TOKYIELD_WEIGHTS", "weights")
W_DINO = os.path.join(W_TIP, "dinov2-small")
PREP = os.path.join(WORK, "prep", "imagenetv2_first.npz")        # first image of every ImageNetV2 class
PREP_COCO = os.path.join(WORK, "prep", "coco.npz")               # first 1000 COCO val2017 images (sorted)
PREP_SECOND = os.path.join(WORK, "prep", "imagenetv2_second.npz")  # main evaluation images
PREP_THIRD = os.path.join(WORK, "prep", "imagenetv2_third.npz")    # test images of the cost estimator
METRICS = ("dino", "clip", "lpips")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Ctx:
    def __init__(self, img_idx, bs=64, rounds=4, prep=PREP):
        d = np.load(prep)
        self.tok = d["tokens"].astype(np.int64)
        self.bs, self.rounds = bs, rounds
        self.vq = Mo.load_vq(W_TIP)
        self.mg = Mo.load_maskgit(W_TIP, half=True)
        self.J = Mo.Judges(os.path.join(W_TIP, "clip-vit-base-patch32"), W_DINO)
        idx = np.unique(np.asarray(img_idx, np.int64))
        self.row = np.full(len(self.tok), -1)
        self.row[idx] = np.arange(len(idx))
        t0 = time.time()
        refs = {"dino": [], "clip": [], "top1": [], "u8": []}
        for s in range(0, len(idx), 32):
            u8 = Mo.vq_decode(self.vq, self.tok[idx[s:s + 32]])
            e = self.J.embed(u8)
            for k in ("dino", "clip", "top1"):
                refs[k].append(e[k])
            refs["u8"].append(u8)
        self.ref = {k: torch.cat(v) for k, v in refs.items()}
        self.cache = {}
        self.n_eval = 0
        log(f"references: {len(idx)} images, {time.time() - t0:.0f} s")

    def ref_batch(self, gi):
        r = torch.as_tensor(self.row[gi], device="cuda")
        out = {k: self.ref[k][r] for k in ("dino", "clip", "top1")}
        out["img"] = self.ref["u8"][r].permute(0, 3, 1, 2).float() / 127.5 - 1
        return out

    def _run(self, gi, known, receiver):
        tok = torch.as_tensor(self.tok[gi], device="cuda")
        if receiver == "mg":
            rx = Mo.complete(self.mg, tok, torch.as_tensor(known, device="cuda"), rounds=self.rounds)
        else:
            rx = torch.as_tensor(Mo.nn_conceal(self.tok[gi], known), device="cuda")
        return self.J.damage(Mo.vq_decode(self.vq, rx), self.ref_batch(gi))

    def evaluate(self, jobs):
        """jobs: list of (global image index, receiver 'mg' or 'nn', known (576,) bool). Returns metric -> (len,)
        damages; identical jobs are computed once and cached across calls (the repair is deterministic)."""
        keys = [(int(i), r, np.packbits(k).tobytes()) for i, r, k in jobs]
        todo = {}
        for key, (i, r, k) in zip(keys, jobs):
            if key not in self.cache and key not in todo and not k.all():
                todo[key] = (i, r, k)
        for r in ("mg", "nn"):
            items = [(key, v) for key, v in todo.items() if v[1] == r]
            for s in range(0, len(items), self.bs):
                b = items[s:s + self.bs]
                gi = np.array([v[0] for _, v in b])
                kn = np.stack([v[2] for _, v in b])
                dm = self._run(gi, kn, r)
                for t, (key, _) in enumerate(b):
                    self.cache[key] = {m: float(dm[m][t]) for m in METRICS}
                self.n_eval += len(b)
        zero = {m: 0.0 for m in METRICS}
        return {m: np.array([self.cache.get(key, zero)[m] for key in keys]) for m in METRICS}

    @torch.no_grad()
    def occlusion(self, img_idx):
        """Costs of IMP (n, 48): CLIP cosine distance after greying one 48 x 64 pixel tile of the error-free decoding."""
        T = tiles()
        out = np.zeros((len(img_idx), N_CB))
        for n, i in enumerate(np.asarray(img_idx)):
            u8 = self.ref["u8"][self.row[i]]  # (384, 384, 3)
            batch = u8[None].repeat(N_CB, 1, 1, 1).clone()
            for j in range(N_CB):
                a, b = divmod(j, 6)
                batch[j, 48 * a:48 * a + 48, 64 * b:64 * b + 64] = 128
            e = self.J.embed(batch)["clip"]
            out[n] = (1 - (e * self.ref["clip"][self.row[i]][None]).sum(-1)).cpu().numpy()
        assert T.shape == (N_CB, 12)
        return out


def known_from(packets, erased):
    kn = np.ones(N_TOK, bool)
    if len(erased):
        kn[packets[np.asarray(sorted(erased))].ravel()] = False
    return kn
