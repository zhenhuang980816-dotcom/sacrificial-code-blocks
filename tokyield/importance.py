# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Importance measures per 3 x 4 tile of the error-free decoding of the 400 second ImageNetV2 images (Section V-C,
"from 1.28 to 2.22 times"):

  ig   integrated gradients (50 midpoint steps from a grey image) of the CLIP ViT-B/32 zero-shot score of the clean
       image's top-1 ImageNet class, |attribution| summed over the 48 x 64 pixels of each tile
  att  attention rollout of DINOv2-S at 224 px (head mean, (A + I) / 2 row-normalized, product over layers), CLS row
       over the 16 x 16 patches, bilinearly upsampled to 384 px and summed per tile
  occ  the occlusion importance of IMP (context.Ctx.occlusion)

Output: an npz with these (400, 48) arrays plus their Spearman correlations with the repair cost t_dino and the
BS-side cost t_clip. sim_fading.py uses them through --extra (schemes IMP-<key>, TokYield cost source k<key>).

python -m tokyield.importance --prep second --tables paper_results/costs/tables_inv2_second.npz \
    --out runs/costs/importance_costs.npz
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .context import W_DINO, Ctx, log
from .cost_tables import prep_path


def tile_sum(m):
    """(B, 384, 384) -> (B, 48) sums over the 8 x 6 tiles of 48 x 64 pixels (tile j = row j // 6, column j % 6)."""
    return m.view(m.shape[0], 8, 48, 6, 64).sum((2, 4)).reshape(m.shape[0], 48)


def spearman(a, b):
    ra, rb = a.argsort(-1).argsort(-1).astype(float), b.argsort(-1).argsort(-1).astype(float)
    ra -= ra.mean(-1, keepdims=True)
    rb -= rb.mean(-1, keepdims=True)
    return (ra * rb).sum(-1) / np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="second")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gidx = np.arange(a.n)
    c = Ctx(gidx, prep=prep_path(a.prep))
    J = c.J
    from transformers import AutoModel
    dino = AutoModel.from_pretrained(W_DINO, attn_implementation="eager").to("cuda").eval()
    ig, att = np.zeros((a.n, 48)), np.zeros((a.n, 48))
    alphas = (torch.arange(a.steps, device="cuda").float() + 0.5) / a.steps
    for n in range(a.n):
        u8 = c.ref["u8"][c.row[n]]
        x = (u8.permute(2, 0, 1).float() / 255.0)[None]  # (1, 3, 384, 384)
        cls = int(c.ref["top1"][c.row[n]])
        x0 = torch.full_like(x, 0.5)
        xs = (x0 + alphas.view(-1, 1, 1, 1) * (x - x0)).requires_grad_(True)
        x224 = F.interpolate(xs, size=224, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        o = J.clip.vision_model(pixel_values=(x224 - J.cm) / J.cs)
        e = F.normalize(J.clip.visual_projection(o.pooler_output).float(), dim=-1)
        score = (e @ J.text[cls]).sum()
        g, = torch.autograd.grad(score, xs)
        attr = ((x - x0) * g.mean(0, keepdim=True)).sum(1).abs()  # (1, 384, 384)
        ig[n] = tile_sum(attr).detach().cpu().numpy()[0]
        with torch.no_grad():
            xi = F.interpolate(x, size=224, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            out = dino(pixel_values=(xi - J.im) / J.is_, output_attentions=True)
            Rm = None
            for A in out.attentions:
                A = A.float().mean(1)[0]
                A = (A + torch.eye(A.shape[-1], device=A.device)) / 2
                A = A / A.sum(-1, keepdim=True)
                Rm = A if Rm is None else A @ Rm
            p = Rm[0, 1:]
            s = int(round(p.numel() ** 0.5))
            mp = F.interpolate(p[-s * s:].view(1, 1, s, s), size=384, mode="bilinear", align_corners=False)[0]
            att[n] = tile_sum(mp).cpu().numpy()[0]
        if n % 50 == 0:
            log(f"importance {n} / {a.n}")
    occ = c.occlusion(gidx)
    tab = dict(np.load(a.tables))
    res = {"ig": ig, "att": att, "occ": occ}
    for k in ("ig", "att", "occ"):
        res[f"rho_{k}_tdino"] = spearman(res[k], tab["t_dino"][:a.n])
        res[f"rho_{k}_tclip"] = spearman(res[k], tab["t_clip"][:a.n])
        log(f"Spearman {k} vs t_dino: mean {res[f'rho_{k}_tdino'].mean():.3f}, vs t_clip {res[f'rho_{k}_tclip'].mean():.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **res)
    log("importance costs done")


if __name__ == "__main__":
    main()
