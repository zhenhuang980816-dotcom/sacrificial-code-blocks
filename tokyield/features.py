# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Inputs of the cost estimator (Section III-A), per tile of the 8 x 6 tile grid:
- 4 structured masking passes of Halton-MaskGIT (tile groups by row and column parity, 12 tiles each, no two sharing
  an edge or a corner; unconditional): the masked negative log-likelihood of the true tokens (nll, Lambda of (9)), the
  expected codebook error with the unit-norm VQ codebook (emb, d of (9)), the predictive entropy (ent, H of (9)) and
  the mean top probability (maxp, rho of (9)), and with --hidden the mean of the last hidden state over the tile's 12
  tokens (hid, h-bar of (10));
- from the source image (the 384 px crop), per 48 x 64 pixel tile: the mean Sobel gradient magnitude of the
  luminance (grad), the luminance standard deviation (std) and the Laplacian variance (lap).

python -m tokyield.features --prep first --n 1000 --hidden --out work/features/first.npz
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import models as Mo
from .context import W_TIP, log
from .cost_tables import prep_path
from .layout import N_CB, TC, tiles

BS = 16


def groups():
    a, b = np.divmod(np.arange(N_CB), TC)
    return (a % 2) * 2 + (b % 2)


@torch.no_grad()
def mask_feats(mg, E, tokens, hidden=False):
    """tokens (B, 576) long on the GPU -> dict of (B, 48) arrays; with hidden=True also 'hid' (B, 48, 1024) float16, the
    mean over each masked tile's 12 tokens of the generator's last hidden state (input of the output head)."""
    T = tiles()
    grp = groups()
    B = len(tokens)
    out = {k: np.zeros((B, N_CB)) for k in ("nll", "emb", "ent", "maxp")}
    if hidden:
        out["hid"] = np.zeros((B, N_CB, mg.hidden_dim), np.float16)
        cap = {}
        hook = mg.head.register_forward_hook(lambda m, i, o: cap.__setitem__("x", i[0]))
    e2 = (E * E).sum(-1)
    for g in range(4):
        sel = np.where(grp == g)[0]
        pos = torch.as_tensor(T[sel].ravel(), device=tokens.device)
        vis = torch.ones(B, tokens.shape[1], dtype=torch.bool, device=tokens.device)
        vis[:, pos] = False
        lp = torch.log_softmax(Mo.masked_logits(mg, tokens, vis)[:, pos], -1)  # (B, 144, V)
        if hidden:
            out["hid"][:, sel] = cap["x"][:, pos].float().view(B, len(sel), -1, mg.hidden_dim).mean(2).half().cpu().numpy()
        p = lp.exp()
        true = tokens[:, pos]
        et = E[true]
        tok = {"nll": -lp.gather(-1, true[..., None])[..., 0],
               "emb": p @ e2 - 2 * (et * (p @ E)).sum(-1) + (et * et).sum(-1),
               "ent": -(p * lp).sum(-1),
               "maxp": p.max(-1).values}
        for k, v in tok.items():
            v = v.view(B, len(sel), -1)
            out[k][:, sel] = (v.mean(-1) if k == "maxp" else v.sum(-1)).cpu().numpy()
    if hidden:
        hook.remove()
    return out


@torch.no_grad()
def pixel_feats(imgs):
    """imgs (B, 384, 384, 3) uint8 numpy -> dict of (B, 48) arrays."""
    x = torch.as_tensor(imgs, device="cuda").float()
    y = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[:, None]  # (B, 1, 384, 384)
    sx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device="cuda")
    lk = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]], device="cuda")
    yp = F.pad(y, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(yp, sx[None, None])
    gy = F.conv2d(yp, sx.T[None, None])
    gm = (gx ** 2 + gy ** 2).sqrt()[:, 0]
    lap = F.conv2d(yp, lk[None, None])[:, 0]
    B = len(imgs)
    tile = lambda z: z.view(B, 8, 48, 6, 64).permute(0, 1, 3, 2, 4).reshape(B, N_CB, -1)
    return {"grad": tile(gm).mean(-1).cpu().numpy(), "std": tile(y[:, 0]).std(-1).cpu().numpy(),
            "lap": tile(lap).var(-1).cpu().numpy()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--hidden", action="store_true", help="also the per-tile mean last hidden state")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(prep_path(a.prep))
    tok, imgs = d["tokens"][:a.n].astype(np.int64), d["imgs"][:a.n]
    mg = Mo.load_maskgit(W_TIP, half=True)
    vq = Mo.load_vq(W_TIP)
    E = F.normalize(vq.quantize.embedding.weight.float(), dim=-1)
    res = {k: [] for k in ("nll", "emb", "ent", "maxp", "grad", "std", "lap") + (("hid",) if a.hidden else ())}
    ms = []
    for s in range(0, a.n, BS):
        tt = torch.as_tensor(tok[s:s + BS], device="cuda")
        torch.cuda.synchronize()
        t1 = time.time()
        mf = mask_feats(mg, E, tt, a.hidden)
        torch.cuda.synchronize()
        ms.append((time.time() - t1) * 1000 / len(tt))
        for k, v in {**mf, **pixel_feats(imgs[s:s + BS])}.items():
            res[k].append(v)
    res = {k: np.concatenate(v) for k, v in res.items()}
    res["idx"] = np.arange(a.n)
    res["ms_per_frame"] = np.array(np.median(ms[1:] if len(ms) > 1 else ms))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(a.out + ".tmp.npz")
    np.savez(tmp, **res)
    os.replace(tmp, a.out)
    log(f"features: {a.n} images, {float(res['ms_per_frame']):.1f} ms per frame for the 4 masked passes")


if __name__ == "__main__":
    main()
