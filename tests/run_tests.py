# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Unit tests of the layout, the snake order (13), the preemption rules (16) and (17), the bitmap share (18), the
overflow probability (20), the spillover fraction (21) and the cost estimator interface. CPU only, no weights or data.

python tests/run_tests.py          (also runs under pytest)
"""
import math
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokyield.layout import CBG, M, N_CB, N_TOK, adjacent, keyed, sac_layout, tiles  # noqa: E402

T, P = 6, 8  # mini-slots per slot and blocks of a user per mini-slot


def random_costs(seed, n=48):
    return np.random.default_rng(seed).gamma(0.6, 1.0, n)


def poisson_tail(lam, k):
    return 1 - sum(math.exp(-lam) * lam ** a / math.factorial(a) for a in range(k + 1))


# ---------------------------------------------------------------- layouts
def test_tiles_partition():
    Tl = tiles()
    assert Tl.shape == (N_CB, M)
    assert np.array_equal(np.sort(Tl.ravel()), np.arange(N_TOK))
    for j, t in enumerate(Tl):
        rows, cols = np.divmod(t, 24)
        assert rows.max() - rows.min() == 2 and cols.max() - cols.min() == 3      # one 3 x 4 tile
        assert rows.min() == 3 * (j // 6) and cols.min() == 4 * (j % 6)           # row-major over the 8 x 6 grid


def test_keyed_permutation():
    a, b = keyed(7), keyed(7)
    assert np.array_equal(a, b) and not np.array_equal(a, keyed(8))
    assert np.array_equal(np.sort(a.ravel()), np.arange(N_TOK))


def test_sac_layout_partition_and_selection():
    """(1), (12) and (14): every token in exactly one block, the S cheapest tiles whole in sacrificial blocks."""
    for seed in range(20):
        c = random_costs(seed)
        for s in (1, 2, 3, 4):
            Pm, sac, bc = sac_layout(seed, c, s, "cheapest", True, "index")
            S = 6 * s
            assert np.array_equal(np.sort(Pm.ravel()), np.arange(N_TOK))
            assert sac.sum() == S
            chosen = sorted(int(np.where((tiles() == Pm[b]).all(1))[0][0]) for b in np.where(sac)[0])
            assert chosen == sorted(np.argsort(c, kind="stable")[:S].tolist())


def test_snake_order():
    """(13): the tile of rank r (by tile index) sits at position k_r = ceil(r / T) of mini-slot t_r, i.e., in block
    j_r = (t_r - 1) P + k_r (1-based), so every mini-slot carries s sacrificial blocks."""
    for seed in range(10):
        c = random_costs(100 + seed)
        for s in (1, 2, 3, 4, 5):
            Pm, sac, _ = sac_layout(seed, c, s, "cheapest", True, "index")
            sel = np.sort(np.argsort(c, kind="stable")[:6 * s])
            for r in range(1, 6 * s + 1):
                k = math.ceil(r / T)
                t = r - (k - 1) * T if k % 2 == 1 else k * T + 1 - r
                j = (t - 1) * P + k
                assert sac[j - 1] and np.array_equal(Pm[j - 1], tiles()[sel[r - 1]])
            per_slot = sac.reshape(T, P)
            assert (per_slot.sum(1) == s).all() and per_slot[:, :s].all()


def test_cost_order_ranks_by_cost():
    c = random_costs(5)
    Pm, sac, bc = sac_layout(5, c, 3, "cheapest", True, "cost")
    ranks = [bc[(t - 1) * P + k - 1] for k in range(1, 4) for t in (range(1, 7) if k % 2 else range(6, 0, -1))]
    assert np.all(np.diff(ranks) >= 0)


def test_block_cost():
    """(15): a sacrificial block costs its tile, an interleaved block the mean tile cost of its tokens, which is at
    least the cost of every sacrificial block of the frame."""
    c = random_costs(11)
    Pm, sac, bc = sac_layout(11, c, 3, "cheapest", True, "index")
    tile_of = np.empty(N_TOK, int)
    tile_of[tiles().ravel()] = np.repeat(np.arange(N_CB), M)
    for b in range(N_CB):
        assert abs(bc[b] - c[tile_of[Pm[b]]].mean()) < 1e-12
    assert bc[~sac].min() >= bc[sac].max() - 1e-12


def test_non_adjacent_rule():
    c = random_costs(3)
    Pm, sac, _ = sac_layout(3, c, 2, "sep", True, "index")
    chosen = [int(np.where((tiles() == Pm[b]).all(1))[0][0]) for b in np.where(sac)[0]]
    adj = adjacent()
    assert not any(adj[a, b] for a in chosen for b in chosen)


# ---------------------------------------------------------------- preemption rules
def layouts(n, s=3, seed=0):
    return [sac_layout(seed + u, random_costs(seed + u), s, "cheapest", True, "index") for u in range(n)]


def check_rule16(kill, need, lay, U, s):
    for t, nd in enumerate(need):
        C = [(u, j) for u in range(U) for j in range(P * t, P * t + P)]
        got = [x for x in C if kill[x]]
        assert len(got) == min(nd, U * P)                                             # (2): demand of the mini-slot
        sac_got = [x for x in got if lay[x[0]][1][x[1]]]
        assert len(sac_got) == min(nd, U * s)                                         # sacrificial blocks first
        key = lambda x: (lay[x[0]][2][x[1]], x)                                       # ties: user, then block
        for group in (True, False):
            inn = [x for x in got if bool(lay[x[0]][1][x[1]]) == group]
            out = [x for x in C if not kill[x] and bool(lay[x[0]][1][x[1]]) == group]
            if inn and out:
                assert max(map(key, inn)) < min(map(key, out))                        # exchange optimality of (16)
    other = np.ones_like(kill)
    for t in range(T):
        other[:, P * t:P * t + P] = False
    assert not (kill & other).any()


def test_rule16_main():
    from tokyield.sim_main import Sim3
    sim = Sim3({}, None, 123, n_slot=30, r=2)
    lay = layouts(4)
    for rho in (0.08, 0.16, 0.32):
        for s in range(30):
            for r in range(2):
                check_rule16(sim.sac(s, r, rho, lay), sim.need(s, r, rho), lay, 4, 3)


def test_rule16_link():
    from tokyield.sim_link import Sim4
    bt = {"ops": {"awgn_0.1": {"p": {"368": 0.1}}}}
    for U in (2, 4, 8):
        sim = Sim4(U, 2, 20, 1, 7, "awgn_0.1", bt)
        lay = layouts(U, seed=50)
        for rho in (0.16, 0.32):
            for s in range(20):
                check_rule16(sim.sac(s, 0, rho, lay), sim.need(s, 0, rho), lay, U, 3)


def test_rule17():
    """(17): the n_t blocks of smallest (1 - eps) c over all blocks of the mini-slot, ties by user then block."""
    from tokyield.sim_fading import Sim4F
    bt = {"ops": {"awgn_0.1": {"p": {"368": 0.1}}}}
    sim = Sim4F(4, 2, 20, 1, 9, "awgn_0.1", bt)
    sim.P = np.random.default_rng(1).uniform(0, 0.6, sim.P.shape)
    lay = layouts(4, seed=70)
    for rho in (0.08, 0.32):
        for s in range(20):
            kill = sim.sac_u(s, 0, rho, lay, csi=True)
            for t, nd in enumerate(sim.need(s, 0, rho)):
                C = [(u, j) for u in range(4) for j in range(P * t, P * t + P)]
                key = lambda x: ((1 - sim.P[s, 0][x]) * lay[x[0]][2][x[1]], x)
                got = [x for x in C if kill[x]]
                out = [x for x in C if not kill[x]]
                assert len(got) == min(nd, 4 * P)
                if got and out:
                    assert max(map(key, got)) < min(map(key, out))


def test_pi_cbg_packing():
    """PI packs the demand of a mini-slot into as few CBGs of 6 blocks as possible."""
    from tokyield.sim_main import Sim3
    sim = Sim3({}, None, 5, n_slot=20, r=1)
    for s in range(20):
        kill, touched = sim.pi(s, 0, 0.16)
        assert kill.sum() == sum(sim.need(s, 0, 0.16))
        assert (np.repeat(touched, CBG, 1) | ~kill).all()                             # killed blocks in touched CBGs
        assert all(kill[u, CBG * g:CBG * g + CBG].any() for u, g in zip(*np.where(touched)))
        assert touched.sum() <= kill.sum()


# ---------------------------------------------------------------- bitmap, overflow and spillover
def test_bitmap_share():
    """(18): h = R_d (N + 16) / (R_b N (M log2 V + 16)) with R_b = 1/4, R_d = 1/2: 1.45 % for the 48-bit map, 2.81 %
    for the 108 index bits of the cost order at s = 3."""
    from tokyield.sim_link import header, parse_sac
    from tokyield.sim_main import header2
    h_map = 0.5 * (48 + 16) / (0.25 * 48 * (12 * 14 + 16))
    h_idx = 0.5 * (18 * 6 + 16) / (0.25 * 48 * (12 * 14 + 16))
    assert abs(header(parse_sac("SAC-idx")) - h_map) < 1e-15 and abs(header2(3, "index") - h_map) < 1e-15
    assert abs(header(parse_sac("SAC")) - h_idx) < 1e-15 and abs(header2(3, "cost") - h_idx) < 1e-15
    assert f"{100 * h_map:.2f}" == "1.45" and f"{100 * h_idx:.2f}" == "2.81"


def test_overflow_formula():
    """(20): P{A > floor(U s / W)}, A ~ Poisson(rho U N / (T W)); 62.0, 21.9 and 4.5 % at 20 % for s = 1, 2, 3, and the
    demands of the slot model overflow the U s sacrificial blocks with this probability."""
    from tokyield.sim_base import lam_of
    from tokyield.sim_main import Sim3
    lam = lam_of(0.2)
    assert abs(lam - 0.2 * 4 * 48 / 12) < 1e-12
    assert [f"{100 * poisson_tail(lam, (4 * s) // 2):.1f}" for s in (1, 2, 3)] == ["62.0", "21.9", "4.5"]
    sim = Sim3({}, None, 99, n_slot=3000, r=1)
    for rho in (0.16, 0.32):
        need = np.array([sim.need(s, 0, rho) for s in range(3000)])
        assert abs((need > 4 * 3).mean() - poisson_tail(lam_of(rho), 6)) < 0.005


def test_spill_formula():
    """(21) at 20 %: 44.1, 12.3 and 2.2 % for s = 1, 2, 3, and the expected spillover of the slot model."""
    from tokyield.sim_base import lam_of
    from tokyield.sim_main import Sim3

    def spill(lam, U, Pp, s, W):
        q = [math.exp(-lam) * lam ** a / math.factorial(a) for a in range(80)]
        num = sum(max(min(W * a, U * Pp) - U * s, 0) * qa for a, qa in enumerate(q))
        den = sum(min(W * a, U * Pp) * qa for a, qa in enumerate(q))
        return num / den

    assert [f"{100 * spill(lam_of(0.2), 4, 8, s, 2):.1f}" for s in (1, 2, 3)] == ["44.1", "12.3", "2.2"]
    sim = Sim3({}, None, 4, n_slot=3000, r=1)
    need = np.array([sim.need(s, 0, 0.32) for s in range(3000)])
    emp = np.maximum(need - 12, 0).sum() / need.sum()
    assert abs(emp - spill(lam_of(0.32), 4, 8, 3, 2)) < 0.01


# ---------------------------------------------------------------- cost estimator interface
def test_estimator_interface():
    """(9) to (11): design matrix (n, 48, 16), MLP scores (n, 48), the capture ratio V and the rank correlation."""
    from tokyield.cost_estimator import FEATS, capture, design, fit, predict, spearman, target
    rng = np.random.default_rng(0)
    f = {k: rng.gamma(1.0, 1.0, (40, N_CB)) for k in FEATS}
    X, mu, sd = design(f)
    assert X.shape == (40, N_CB, 16) and np.allclose(X.reshape(-1, 16).mean(0), 0, atol=1e-6)
    X2, _, _ = design(f, mu, sd)
    assert np.allclose(X, X2)
    tc = np.exp(X[..., 0] + 0.1 * rng.standard_normal((40, N_CB)))
    net = fit(X, target(tc), (32,), epochs=30)
    y = predict(net, X)
    assert y.shape == (40, N_CB) and spearman(y, tc) > 0.5
    assert abs(capture(tc, tc, tc) - 1.0) < 1e-12 and capture(y, tc, tc) >= 1.0 - 1e-12


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    fails = 0
    for fn in TESTS:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception:  # noqa: BLE001
            fails += 1
            print("FAIL", fn.__name__)
            traceback.print_exc()
    print(f"{len(TESTS) - fails} of {len(TESTS)} tests pass")
    sys.exit(1 if fails else 0)
