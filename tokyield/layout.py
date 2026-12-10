# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Code block layouts of a frame, the fixed content-agnostic orders, the cost tables of the first ImageNetV2 images,
and the paired bootstrap helpers.

A frame has G x G = 24 x 24 tokens in N = 48 code blocks of M = 12 tokens (Section II-A).
  tiles       spatial layout: 3 x 4 token tiles, row-major over the 8 x 6 tile grid (tile j = row j // 6, column j % 6)
  keyed       interleaved layout: one random token permutation per image (seed 10000 + image index) cut into 48 blocks
  sac_layout  sacrificial code block layout of TokYield, (12) to (15)
"""
import numpy as np

G = 24
N_TOK = G * G
M = 12
N_CB = 48
TH, TW = 3, 4                      # tile height and width in tokens
TR, TC = G // TH, G // TW          # 8 tile rows, 6 tile columns
B_BOOT = 10000                     # bootstrap resamples of the slots
SEED = 20261103                    # seed of the bootstrap resamples


def tiles():
    return np.array([[(a * TH + r) * G + b * TW + c for r in range(TH) for c in range(TW)]
                     for a in range(TR) for b in range(TC)])


def keyed(i):
    return np.random.default_rng(10_000 + int(i)).permutation(N_TOK).reshape(N_CB, M)


def tile_centers():
    a, b = np.divmod(np.arange(N_CB), TC)
    return np.stack([a * TH + (TH - 1) / 2, b * TW + (TW - 1) / 2], 1)


def fps_order(start=0):
    """Farthest-point order of the 48 tiles (Euclidean distance of tile centres in token units), ties to the
    smaller index: the content-agnostic order of SPR, which spreads the preempted blocks over the frame."""
    c = tile_centers()
    d = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))
    order = [start]
    mind = d[start].copy()
    mind[start] = -1
    for _ in range(N_CB - 1):
        j = int(np.argmax(mind))  # argmax returns the first maximum: ties to the smaller index
        order.append(j)
        mind = np.minimum(mind, d[j])
        mind[order] = -1
    return np.array(order)


def tile_dist():
    c = tile_centers()
    return np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))


def adjacent():
    """(48, 48) bool: tiles sharing an edge."""
    a, b = np.divmod(np.arange(N_CB), TC)
    return (np.abs(a[:, None] - a[None]) + np.abs(b[:, None] - b[None])) == 1


def cheapest(cost, k):
    return np.argsort(np.asarray(cost), kind="stable")[:k]


def cheapest_sep(cost, k):
    """Non-adjacent tiles (Table IV): cheapest first, skipping tiles that share an edge with a chosen tile; fill by
    cost if short."""
    adj = adjacent()
    order = np.argsort(np.asarray(cost), kind="stable")
    sel = []
    for j in order:
        if len(sel) == k:
            break
        if not any(adj[j, s] for s in sel):
            sel.append(int(j))
    for j in order:
        if len(sel) == k:
            break
        if int(j) not in sel:
            sel.append(int(j))
    return np.array(sel)


CBG = 6  # code blocks per code block group: NR's maximum of 8 groups per transport block of 48 code blocks


def sac_layout(i, cost, s, rule, interleave=True, order="cost"):
    """Sacrificial code block layout of image i, (12) to (15): the S = 6 s tiles of lowest cost (rule 'cheapest', (12),
    ties to the smaller tile index; rule 'sep' skips adjacent tiles), ranked by tile number (order 'index', signalled
    by the 48-bit map of (18)) or by cost (order 'cost', signalled by ranked tile numbers), placed in the snake order
    of (13) at the first s block positions of the 6 mini-slots; the other tokens permuted with key 30000 + i into the
    remaining blocks, (14) (interleave=False: the remaining tiles whole, in tile order).
    Returns (48, 12) token indices per block, sacrificial flags (48,) and block costs (48,) of (15) (a sacrificial
    block costs its tile's cost, an interleaved block the mean tile cost of its tokens)."""
    cost = np.asarray(cost, float)
    S = 6 * s
    sel = cheapest(cost, S) if rule == "cheapest" else cheapest_sep(cost, S)
    sel = np.sort(sel) if order == "index" else sel[np.argsort(cost[sel], kind="stable")]
    T = tiles()
    P = np.zeros((N_CB, M), int)
    sac = np.zeros(N_CB, bool)
    bc = np.zeros(N_CB)
    for r, j in enumerate(sel):
        q, k = divmod(r, 6)
        b = 8 * (k if q % 2 == 0 else 5 - k) + q
        P[b], sac[b], bc[b] = T[j], True, cost[j]
    tile_of = np.empty(N_TOK, int)
    tile_of[T.ravel()] = np.repeat(np.arange(N_CB), M)
    if interleave:
        rest = np.setdiff1d(np.arange(N_TOK), T[sel].ravel())
        perm = np.random.default_rng(30_000 + int(i)).permutation(rest)
        for n, b in enumerate(np.where(~sac)[0]):
            P[b] = perm[n * M:(n + 1) * M]
            bc[b] = cost[tile_of[P[b]]].mean()
    else:
        for j, b in zip(np.setdiff1d(np.arange(N_CB), sel), np.where(~sac)[0]):
            P[b], bc[b] = T[j], cost[j]
    return P, sac, bc


def load_tables(ref_dir):
    """Single-block repair costs of the first ImageNetV2 images (cost_tables.py on the 1000 first images): the even
    rows 0, 2, ..., 998 (t_*, k_clip; the calibration frames of the depth) and the odd rows 1, 3, ..., 999 (t_*).
    Both sets together train the cost estimator. Returns (even-row dict, odd-row dict)."""
    ev = dict(np.load(f"{ref_dir}/first_even.npz"))
    at = dict(np.load(f"{ref_dir}/first_odd.npz"))
    return ev, at


def boot_idx(n, seed=SEED):
    return np.random.default_rng(seed).integers(0, n, (B_BOOT, n))


def ci(s):
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
