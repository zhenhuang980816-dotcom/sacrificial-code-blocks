# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Frequency-selective fading of Section II-B (Table III, Fig. 6(b)) and the importance costs of Section V-C (IMP-att,
IMP-ig, IMP-occ), with the slot model of sim_link.py (same seed, so the demands, background uniforms and RND
permutations are those of sim_link.py).

Fading (channel bf_*): user u occupies a quarter of the band (736 subcarriers of 30 kHz), block j of a frame lies in
mini-slot j // 8 at frequency position k = j % 8 (92 subcarriers). The power gain of block j is |H_u(f_k)|^2 at the
centre subcarrier of position k, where H_u is the frequency response of an exponential power delay profile with RMS
delay spread --ds (default 100 ns, 3GPP TR 38.901 Table 7.7.3-1), taps every 1/(4096 x 30 kHz), unit mean power,
independent across users, slots and draws, constant over the slot. The block error rate is the AWGN curve of
bler.py at gamma-bar plus 10 log10 |H|^2, where gamma-bar is the mean Es/N0 of the operating point bf_0.1 or bf_0.03.
The gains come from a separate generator (seed + 1). Channels awgn_* keep the AWGN background errors.

Additional TokYield options: 'u', the rule (17) over all blocks of the mini-slot (TokYield-CSI with 'csi', key
(1 - eps) c); 'k<name>', layout costs from --extra[<name>]. Additional schemes: IMP-<name>, the blocks of lowest
--extra[<name>] first.

python -m tokyield.sim_fading --cfg f3_bf0.1 --chan bf_0.1 --prep second \
    --tables paper_results/costs/tables_inv2_second.npz --pols T0 IL0 SAC-idx0 RND POS IL-RND IL-PI0 CH IL-CH CA IL-CA \
    ORC SAC-idx SAC-idx-csi SAC-idx-u SAC-idx-csi-u --out runs/fading/e3f_bf0.1.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .context import METRICS, Ctx, known_from, log
from .cost_tables import prep_path
from .layout import CBG, N_CB, keyed, sac_layout, tiles
from .sim_link import LOADS, MS, SEED, SNR_N, Sim4, awgn_at, header, parse_sac

SCS, NFFT, SC_USER, SC_BLOCK = 30e3, 4096, 736, 92


def parse(name):
    toks = name.split("-")
    u = "u" in toks[1:]
    ks = [t[1:] for i, t in enumerate(toks) if i > 0 and t.startswith("k") and len(t) > 1]
    o = parse_sac("-".join(t for i, t in enumerate(toks)
                           if not (i > 0 and (t == "u" or (t.startswith("k") and len(t) > 1)))))
    o["u"] = u
    o["ckey"] = ks[0] if ks else None
    return o


def freq_gains(rng, shape, U, ds):
    """(..., U, 8) power gains |H|^2 at the centre subcarriers of the 8 frequency positions of every user."""
    ts = 1 / (SCS * NFFT)
    L = int(np.ceil(8 * ds / ts)) + 1
    pdp = np.exp(-np.arange(L) * ts / ds)
    pdp /= pdp.sum()
    h = (rng.standard_normal(shape + (U, L)) + 1j * rng.standard_normal(shape + (U, L))) * np.sqrt(pdp / 2)
    sc = (np.arange(U)[:, None] * SC_USER + np.arange(8)[None] * SC_BLOCK + SC_BLOCK // 2)  # (U, 8)
    f = sc * SCS
    E = np.exp(-2j * np.pi * f[..., None] * (np.arange(L) * ts))  # (U, 8, L)
    H = np.einsum("...ul,ukl->...uk", h, E)
    return np.abs(H) ** 2


class Sim4F(Sim4):
    def __init__(self, U, W, n_slot, R, seed, chan, bt, ds=100e-9):
        super().__init__(U, W, n_slot, R, seed, chan, bt)
        self.fading = "none" if chan.startswith("awgn") else "freq"
        if self.fading == "freq":
            op = bt["ops"][chan]
            g = freq_gains(np.random.default_rng(seed + 1), (n_slot, R), U, ds)  # (n_slot, R, U, 8)
            self.gain = g
            gb = np.tile(g, (1, 1, 1, MS))  # block j -> position j % 8
            self.P = awgn_at(bt["snrs"], bt["bler"][SNR_N], op["snr"] + 10 * np.log10(gb))

    def sac_u(self, s, r, rho, lay, csi=False):
        """Rule (17): the n_t blocks of lowest key over all blocks of the mini-slot (key c, or (1 - eps) c with csi)."""
        kill = np.zeros((self.U, N_CB), bool)
        for t, nd in enumerate(self.need(s, r, rho)):
            if nd == 0:
                continue
            C = self.cand(t)
            if csi:
                key = lambda x: ((1 - self.P[s, r][x]) * lay[x[0]][2][x[1]], x)
            else:
                key = lambda x: (lay[x[0]][2][x[1]], x)
            for x in sorted(C, key=key)[:nd]:
                kill[x] = True
        return kill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--prep", required=True, help="second or a prep npz (rows 0..n_img-1)")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--bler", default="paper_results/link/bler_points.json")
    ap.add_argument("--chan", default="bf_0.1", help="bf_0.1, bf_0.03 (fading) or awgn_*")
    ap.add_argument("--ds", type=float, default=100e-9)
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--w", type=int, default=2)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--n_img", type=int, default=400)
    ap.add_argument("--loads", type=float, nargs="*", default=list(LOADS))
    ap.add_argument("--pols", nargs="*", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--extra", default=None, help="npz of extra (n, 48) costs (importance.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    U = a.users
    n_slot = a.n_img // U
    R = a.draws
    rx = ["mg"] * U
    tab = dict(np.load(a.tables))
    bt = json.load(open(a.bler))
    sim = Sim4F(U, a.w, a.n_img // U, a.draws, a.seed, a.chan, bt, a.ds)
    gidx = np.arange(U * n_slot)
    nimg = U * (a.n_img // U)
    cost_tab = {"CA": tab["t_clip"], "ORC": tab["t_dino"], "IL-CA": tab["k_clip"]}
    prior = tab["t_dino"][:nimg].mean(0)
    extra = dict(np.load(a.extra)) if a.extra else {}
    f = Path(a.out)
    f.parent.mkdir(parents=True, exist_ok=True)
    res = dict(np.load(f)) if f.exists() else {}
    res[f"{a.cfg}|meta"] = np.array([U, a.w, n_slot, R])
    if sim.fading == "freq":
        res[f"{a.cfg}|gain"] = sim.gain
        res[f"{a.cfg}|P"] = sim.P
    ctx = Ctx(gidx, prep=prep_path(a.prep))
    T = tiles()

    def run(pol, rho):
        key = f"{a.cfg}|{pol}|{rho:g}"
        if f"{key}|dino" in res:
            return
        base = pol[:-1] if pol.endswith("0") and pol not in ("PI0", "IL-PI0") else pol
        lays = None
        if base.startswith("SAC"):
            o = parse(base)
            src = extra[o["ckey"]] if o["ckey"] else tab["t_clip"]
            lays = [sac_layout(int(gidx[n]), src[n], o["s"], o["rule"], o["interleave"], o["order"])
                    for n in range(len(gidx))]
            res[f"{a.cfg}|{base}|header"] = np.array(header(o))
        jobs, nk, ne, nx = [], [], [], []
        for s in range(n_slot):
            for r in range(R):
                touched = np.zeros((U, N_CB // CBG), bool)
                P = sim.P[s, r]
                if rho == 0:
                    kill = np.zeros((U, N_CB), bool)
                elif base in ("RND", "IL-RND"):
                    kill = sim.rnd(s, r, rho)
                elif base in ("PI0", "IL-PI0"):
                    kill, touched = sim.pi(s, r, rho)
                elif base == "POS":
                    kill = sim.by_cost(s, r, rho, np.stack([prior] * U), kills_tie=True)
                elif base in ("CA", "ORC", "IL-CA"):
                    kill = sim.by_cost(s, r, rho, np.stack([cost_tab[base][U * s + u] for u in range(U)]))
                elif base.startswith("IMP-"):
                    kill = sim.by_cost(s, r, rho, np.stack([extra[base[4:]][U * s + u] for u in range(U)]))
                elif base in ("CH", "IL-CH"):
                    kill = sim.by_cost(s, r, rho, -sim.P[s, r])
                elif base.startswith("SAC"):
                    o = parse(base)
                    if o["u"]:
                        kill = sim.sac_u(s, r, rho, lays[U * s:U * s + U], o.get("csi", False))
                    else:
                        kill = sim.sac(s, r, rho, lays[U * s:U * s + U], o["rord"], o.get("csi", False))
                else:
                    raise ValueError(pol)
                er = kill | (sim.UC[s, r] < P)
                for u in range(U):
                    n = U * s + u
                    g = int(gidx[n])
                    lay = lays[n][0] if lays else (keyed(g) if base.startswith("IL") else T)
                    jobs.append((g, rx[u], known_from(lay, np.where(er[u])[0])))
                    nk.append(int(kill[u].sum()))
                    ne.append(int(er[u].sum()))
                    nx.append(int(CBG * touched[u].sum()))
        dm = ctx.evaluate(jobs)
        shp = (n_slot, R, U)
        for m in METRICS:
            res[f"{key}|{m}"] = dm[m].reshape(shp)
        res[f"{key}|n_kill"] = np.array(nk).reshape(shp)
        res[f"{key}|n_erased"] = np.array(ne).reshape(shp)
        tmp = Path(str(f) + ".tmp.npz")
        np.savez(tmp, **res)
        tmp.replace(f)
        log(f"{key}: erased {np.mean(ne):.2f} killed {np.mean(nk):.2f}, repairs so far {ctx.n_eval}")

    for pol in a.pols:
        if pol in ("T0", "IL0") or (pol.endswith("0") and pol.startswith("SAC")):
            run(pol, 0.0)
            continue
        for rho in a.loads:
            run(pol, rho)
    log(f"{a.cfg} done:", " ".join(a.pols))


if __name__ == "__main__":
    main()
