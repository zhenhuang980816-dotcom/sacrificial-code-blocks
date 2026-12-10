# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Cost estimator of Section III-A, (9) to (11): a multilayer perceptron with hidden layers of 256 and 64 units on the
standardized per-tile mean hidden state and the 16 scalar inputs (the 7 features, their means over the 4-neighbour
tiles, row and column), trained with the listwise loss (11) at temperature 0.5 (Adam, learning rate 1e-3, weight
decay 1e-4, 60 epochs, batches of 32 frames, seed 0) on the 1000 first ImageNetV2 images with their exact BS-side
costs t_clip. Reports the capture ratio V on the second images (true DINOv2 damage of the 18 tiles of lowest score
over that of the 18 tiles of lowest exact cost) and writes the scores of the test images (score_new) and the
position prior used as costs in Table IV (pos_prior, the mean BS-side cost of the first images).

python -m tokyield.cost_estimator --ref paper_results/costs/first_images --feats_old work/features/first.npz \
    --feats_val work/features/second.npz --tables_val paper_results/costs/tables_inv2_second.npz \
    --feats_test work/features/third.npz --out runs/costs/estimator_third.npz --choice runs/costs/estimator_third.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .context import log
from .layout import N_CB, TC, adjacent, load_tables

S = 18
FEATS = ("nll", "emb", "ent", "maxp", "grad", "std", "lap")
LOGF = ("nll", "emb", "ent", "grad", "std", "lap")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def design(f, mu=None, sd=None):
    """(n, 48, 16): the 7 features (log1p of the positive heavy-tailed ones), their 4-neighbour means, row and column."""
    x = np.stack([np.log1p(np.maximum(f[k], 0)) if k in LOGF else f[k] for k in FEATS], -1)
    adj = adjacent().astype(float)
    nb = np.einsum("jk,nkf->njf", adj / adj.sum(1, keepdims=True), x)
    a, b = np.divmod(np.arange(N_CB), TC)
    rc = np.broadcast_to(np.stack([a / 7, b / 5], -1), x.shape[:2] + (2,))
    X = np.concatenate([x, nb, rc], -1)
    if mu is None:
        mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-8
    return (X - mu) / sd, mu, sd


def target(tc):
    z = np.log(tc + 1e-6)
    return (z - z.mean(1, keepdims=True)) / (z.std(1, keepdims=True) + 1e-8)


def spearman(a, b):
    ra, rb = a.argsort(1).argsort(1), b.argsort(1).argsort(1)
    ra, rb = ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True)
    return float(((ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))).mean())


def capture(score, tc, td):
    """V: mean over images of sum t_dino over the S lowest scores / sum t_dino over the S lowest t_clip."""
    pick = lambda s: np.argsort(s, 1, kind="stable")[:, :S]
    num = np.take_along_axis(td, pick(score), 1).sum(1)
    den = np.take_along_axis(td, pick(tc), 1).sum(1)
    return float((num / den).mean())


def mlp(d_in, widths):
    layers, d = [], d_in
    for w in widths:
        layers += [torch.nn.Linear(d, w), torch.nn.ReLU()]
        d = w
    return torch.nn.Sequential(*layers, torch.nn.Linear(d, 1)).to(DEV)


def fit(X, y, widths, epochs, seed=0):
    """X (n, 48, d), y (n, 48) standardized log costs; listwise loss (11) over batches of 32 images."""
    torch.manual_seed(seed)
    net = mlp(X.shape[-1], widths)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    yt = torch.as_tensor(y, dtype=torch.float32, device=DEV)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for s in range(0, len(Xt), 32):
            b = perm[s:s + 32].to(DEV)
            pred = net(Xt[b])[..., 0]                      # (B, 48)
            tgt = torch.softmax(-yt[b] / 0.5, -1)
            lo = -(tgt * torch.log_softmax(-pred, -1)).sum(-1).mean()
            opt.zero_grad()
            lo.backward()
            opt.step()
    return net


def predict(net, X):
    with torch.no_grad():
        return net(torch.as_tensor(X, dtype=torch.float32, device=DEV))[..., 0].cpu().numpy()


def hid(f, mu=None, sd=None):
    h = f["hid"].astype(np.float32)
    if mu is None:
        mu, sd = h.reshape(-1, h.shape[-1]).mean(0), h.reshape(-1, h.shape[-1]).std(0) + 1e-6
    return (h - mu) / sd, mu, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="folder of the cost tables of the first images")
    ap.add_argument("--feats_old", required=True)
    ap.add_argument("--feats_val", required=True)
    ap.add_argument("--tables_val", required=True)
    ap.add_argument("--feats_test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--choice", required=True)
    ap.add_argument("--epochs_h", type=int, default=60)
    a = ap.parse_args()
    ev, at = load_tables(a.ref)
    fo = dict(np.load(a.feats_old))
    fv, ft = dict(np.load(a.feats_val)), dict(np.load(a.feats_test))
    tv = dict(np.load(a.tables_val))
    rows = np.concatenate([ev["idx"], at["idx"]])
    rows_ok = np.isin(rows, fo["idx"])
    rows = rows[rows_ok]
    tc_tr = np.concatenate([ev["t_clip"], at["t_clip"]])[rows_ok]
    sub = lambda f, r: {k: f[k][r] for k in f if k not in ("idx", "ms_per_frame")}
    ftr, fva, fte = sub(fo, rows), sub(fv, np.arange(len(fv["idx"]))), sub(ft, np.arange(len(ft["idx"])))
    nva = len(fva["nll"])
    Xs_tr, mu, sd = design(ftr)
    Xs_va, Xs_te = design(fva, mu, sd)[0], design(fte, mu, sd)[0]
    Xh_tr, hmu, hsd = hid(ftr)
    Xh_va, Xh_te = hid(fva, hmu, hsd)[0], hid(fte, hmu, hsd)[0]
    cat = lambda h, s: np.concatenate([h, s], -1)
    y = target(tc_tr)
    net = fit(cat(Xh_tr, Xs_tr), y, (256, 64), a.epochs_h)
    sv, st = predict(net, cat(Xh_va, Xs_va)), predict(net, cat(Xh_te, Xs_te))
    tc_va, td_va = tv["t_clip"][:nva], tv["t_dino"][:nva]
    table = {"V": capture(sv, tc_va, td_va), "rho_clip": spearman(sv, tc_va), "rho_dino": spearman(sv, td_va)}
    pos_prior = np.concatenate([ev["t_clip"], at["t_clip"]]).mean(0)
    res = {"score_new": st, "pos_prior": pos_prior, "ms_per_frame": ft["ms_per_frame"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(a.out + ".tmp.npz")
    np.savez(tmp, **res)
    os.replace(tmp, a.out)
    ch = {"validation": table, "n_train": int(len(rows)), "n_val": int(nva),
          "ms_per_frame_masked_passes": float(ft["ms_per_frame"])}
    json.dump(ch, open(a.choice + ".tmp", "w"), indent=1)
    os.replace(a.choice + ".tmp", a.choice)
    log("cost estimator:", json.dumps(ch))


if __name__ == "__main__":
    main()
