# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Supported URLLC loads, gains and paired bootstrap intervals (Section V) from the simulation outputs.

The damage curve of a scheme holds the mean damage at the loads 0, 2, 4, 8, 16, 32 %, starting from the zero-load floor
of its layout (T0 spatial, IL0 interleaved, <TokYield variant>0). The quality targets D*_4 and D*_8 are the damages of
RND at 4 % and 8 %, the supported load (8) follows by linear interpolation, TokYield deducts its bitmap share h (18),
and the 95 % intervals come from 10000 paired bootstrap resamples of the slots (seed 20261103).

Names inside the result files (see names.py): SACN is TokYield of Table I (SAC after table1()), SAC-idx is TokYield in
the link-level runs (SAC after g4_cfgs()), PI0 and IL-PI0 are PI and IL-PI, PI1 and IL-PI1 are PI-CBG and IL-PI-CBG,
ORC is CA-ORC.

python -m tokyield.analysis --results paper_results --out paper_results/derived
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .layout import boot_idx, ci

RHO = np.array([0.0, 0.02, 0.04, 0.08, 0.16, 0.32])
OPS = ("awgn_0.1", "awgn_0.01")
AGN = ("RND", "PRP", "SPR", "POS", "IL-RND", "IL-PRP", "PI0", "IL-PI0")   # set A of Table I
CTRL = AGN + ("CA", "IL-CA")
REPORT = ("CA", "IL-CA", "ORC")
AGN_LINK = ("RND", "POS", "IL-RND", "IL-PI0")                             # set A of the link-level runs
AGN_FADING = AGN_LINK + ("CH", "IL-CH")                                    # set A under fading


# ---------------------------------------------------------------- supported load and slot curves
def supported(y, dstar):
    """y (B, 6) curves, dstar (B,) -> (B,) largest load before the curve first exceeds dstar (linear interpolation;
    0.32 when never exceeded, flagged as censored)."""
    ex = y > dstar[:, None]
    has = ex.any(1)
    j = np.where(has, ex.argmax(1), len(RHO))
    L = np.full(len(y), RHO[-1])
    for b in np.where(has)[0]:
        jj = j[b]
        if jj == 0:
            L[b] = 0.0
        else:
            y0, y1 = y[b, jj - 1], y[b, jj]
            L[b] = RHO[jj - 1] + (dstar[b] - y0) / (y1 - y0) * (RHO[jj] - RHO[jj - 1])
    return L, ~has


def base_of(pol):
    return "SAC0" if pol == "SAC" else ("IL0" if pol.startswith("IL") else "T0")


def slot_curve(d, op, pol, key="dino"):
    """(n_slot, 6): slot means over draws and users at rho = 0, 2, ..., 32 %."""
    cols = [d[f"{op}|{base_of(pol)}|0|{key}"]] + [d[f"{op}|{pol}|{r:g}|{key}"] for r in RHO[1:]]
    return np.stack([c.mean((1, 2)) for c in cols], 1)


def interp(curve, x):
    """curve (B, 6) on RHO, x (B,) -> (B,) linear interpolation."""
    return np.array([np.interp(xx, RHO, c) for c, xx in zip(curve, x)])


def pi_q(d0, d1, rr, rho_s, dstar, h):
    """Resource ratio Q of (27) with f* of (26), per sample: d0, d1 the curves without and with full CBG retransmission, rr the
    retransmitted fraction of the eMBB resources, rho_s the load TokYield supports, dstar the target."""
    D0, D1, Rr = interp(d0, rho_s), interp(d1, rho_s), interp(rr, rho_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.clip(np.where(D0 > D1, (D0 - dstar) / (D0 - D1), 0.0), 0, 1)
    f = np.where(D0 <= dstar, 0.0, f)
    reach = D1 <= dstar
    q = np.where(reach | (D0 <= dstar), (rho_s + f * Rr) / (rho_s + h), np.inf)
    return q, f, f * Rr, D0, D1, Rr


# ---------------------------------------------------------------- Table I
def analyze(d, s, metric="dino", h=0.0):
    """Supported loads, gains and the CBG resource ratio of the Table I schemes for one data set."""
    n = d["awgn_0.1|T0|0|dino"].shape[0]
    I = boot_idx(n)
    out = {"n_slots": n, "s": s, "header": h, "ops": {}}
    for op in OPS:
        pols = AGN + REPORT + ("SAC",)
        C = {p: slot_curve(d, op, p, metric) for p in pols}
        # PI-CBG: damage with full retransmission and retransmitted blocks per frame (fraction of 48)
        for lay, p0, p1 in (("tiles", "PI0", "PI1"), ("keyed", "IL-PI0", "IL-PI1")):
            C[p1] = slot_curve(d, op, p1, metric)
            C[f"r|{lay}"] = np.stack([np.zeros(n)] + [d[f"{op}|{p1}|{r:g}|n_retx"].mean((1, 2)) / 48 for r in RHO[1:]], 1)
            C[f"x|{lay}"] = np.stack([np.zeros(n)] + [(d[f"{op}|{p1}|{r:g}|n_retx"] > 0).mean((1, 2)) for r in RHO[1:]], 1)
        full = {p: c.mean(0)[None] for p, c in C.items()}
        boot = {p: np.stack([c[I[b]].mean(0) for b in range(len(I))]) for p, c in C.items()}
        o = {"curves": {p: v[0].tolist() for p, v in full.items() if not p.startswith(("r|", "x|"))},
             "retx": {lay: {"r": full[f"r|{lay}"][0].tolist(), "frames": full[f"x|{lay}"][0].tolist()}
                      for lay in ("tiles", "keyed")},
             "targets": {}}
        for tgt, col in (("D4", 2), ("D8", 3)):
            t = {}
            Lf, Lb = {}, {}
            for src, store in ((full, Lf), (boot, Lb)):
                ds = src["RND"][:, col]
                for p in AGN + REPORT + ("SAC",):
                    L, cens = supported(src[p], ds)
                    store[p] = (L - h, cens) if p == "SAC" else (L, cens)
            t["L"] = {p: {"est": float(Lf[p][0][0]), "censored": bool(Lf[p][1][0]), "ci": ci(Lb[p][0])} for p in Lf}
            sac_f, sac_b = Lf["SAC"][0][0], Lb["SAC"][0]
            agn_f = max(AGN, key=lambda p: Lf[p][0][0])
            agn_b = np.max(np.stack([Lb[p][0] for p in AGN]), 0)
            t["vs_rnd"] = {"est": float(sac_f / Lf["RND"][0][0]), "ci": ci(sac_b / Lb["RND"][0])}
            t["vs_agn"] = {"est": float(sac_f / Lf[agn_f][0][0]), "ci": ci(sac_b / agn_b), "best": agn_f}
            t["vs"] = {p: {"est": float(sac_f / Lf[p][0][0]), "ci": ci(sac_b / Lb[p][0])} for p in CTRL + ("ORC",)}
            # PI-CBG at the URLLC load TokYield carries (after the bitmap), quality target D*
            q = {}
            for lay, p0, p1 in (("tiles", "PI0", "PI1"), ("keyed", "IL-PI0", "IL-PI1")):
                for src, tag in ((full, "f"), (boot, "b")):
                    ds = src["RND"][:, col]
                    rs = np.full(len(ds), sac_f) if tag == "f" else sac_b
                    q[(lay, tag)] = pi_q(src[p0], src[p1], src[f"r|{lay}"], rs, ds, h)
            qf = {lay: q[(lay, "f")] for lay in ("tiles", "keyed")}
            best_f = min(qf, key=lambda lay: qf[lay][0][0])
            qb = np.minimum(q[("tiles", "b")][0], q[("keyed", "b")][0])
            t["PI"] = {"Q": {"est": float(qf[best_f][0][0]), "ci": ci(np.where(np.isinf(qb), 1e9, qb)), "best": best_f},
                       "per_layout": {lay: {"Q": float(v[0][0]), "f": float(v[1][0]), "r_star": float(v[2][0]),
                                            "D0": float(v[3][0]), "D1": float(v[4][0]), "r_full": float(v[5][0]),
                                            "frames_full": float(interp(full[f"x|{lay}"], np.array([sac_f]))[0])}
                                      for lay, v in qf.items()},
                       "rho_s": float(sac_f), "dstar": float(full["RND"][0, col])}
            o["targets"][tgt] = t
        out["ops"][op] = o
    return out


def rename(d, old, new):
    """Rename the scheme field of every key `cfg|old|...` (or `op|old|...`) to `new`."""
    out = {}
    for k, v in d.items():
        p = k.split("|")
        if len(p) >= 2 and p[1] == old:
            p[1] = new
        out["|".join(p)] = v
    return out


def table1(d, s, h):
    """analyze() with the SACN keys as SAC; DINOv2 and LPIPS."""
    d = rename(rename(d, "SACN", "SAC"), "SACN0", "SAC0")
    return {"dino": analyze(d, s, "dino", h), "lpips": analyze(d, s, "lpips", h)}


def factors(t1):
    """Table II: background and slope factors of CA, IL-CA and TokYield with respect to IL-RND at p0 = 10 %, before the
    bitmap deduction."""
    o = t1["dino"]["ops"]["awgn_0.1"]
    cur = o["curves"]
    out = {}
    for tgt, col in (("D4", 2), ("D8", 3)):
        ds = cur["RND"][col]
        L = {p: v["est"] for p, v in o["targets"][tgt]["L"].items()}
        L["SAC"] = L["SAC"] + t1["h"]
        fl = {"CA": cur["CA"][0], "IL-CA": cur["IL-CA"][0], "SAC": cur["SAC"][0], "IL-RND": cur["IL-RND"][0]}
        r = {}
        for p in ("CA", "IL-CA", "SAC"):
            bg = (ds - fl[p]) / (ds - fl["IL-RND"])
            ratio = L[p] / L["IL-RND"]
            r[p] = {"background": bg, "slope": ratio / bg, "ratio": ratio}
        out[tgt] = r
    return out


def metric_gain(d, m, h, pols=AGN, sac="SACN", op_list=OPS):
    """Supported loads at the RND targets for metric m, TokYield variant `sac` minus h, gain over the best of pols."""
    out = {}
    for op in op_list:
        C = {}
        for p in pols + (sac,):
            base = f"{sac}0" if p == sac else ("IL0" if p.startswith("IL") else "T0")
            try:
                cols = [d[f"{op}|{base}|0|{m}"]] + [d[f"{op}|{p}|{r:g}|{m}"] for r in RHO[1:]]
            except KeyError:
                continue
            C[p] = np.stack([c.mean((1, 2)) for c in cols], 1)
        if "RND" not in C or sac not in C:
            continue
        n = C["RND"].shape[0]
        I = boot_idx(n)
        full = {p: c.mean(0)[None] for p, c in C.items()}
        boot = {p: np.stack([c[I[b]].mean(0) for b in range(len(I))]) for p, c in C.items()}
        r = {"curves": {p: v[0].tolist() for p, v in full.items()}}
        agn = [p for p in pols if p in C]
        for tgt, col in (("D4", 2), ("D8", 3)):
            Lf = {p: supported(full[p], full["RND"][:, col])[0] - (h if p == sac else 0) for p in C}
            Lb = {p: supported(boot[p], boot["RND"][:, col])[0] - (h if p == sac else 0) for p in C}
            best = max(agn, key=lambda p: Lf[p][0])
            agn_b = np.max(np.stack([Lb[p] for p in agn]), 0)
            r[tgt] = {"L": {p: float(v[0]) for p, v in Lf.items()}, "best": best,
                      "gain": {"est": float(Lf[sac][0] / Lf[best][0]), "ci": ci(Lb[sac] / agn_b)},
                      "vs_rnd": {"est": float(Lf[sac][0] / Lf["RND"][0]), "ci": ci(Lb[sac] / Lb["RND"])}}
        out[op] = r
    return out


def spill(d, s):
    """Simulated spillover fraction of TokYield (share of its preempted blocks outside the sacrificial blocks) and the
    overflow probability of the sacrificial blocks of a mini-slot (demand above U s = 4 s blocks)."""
    out = {}
    for op in OPS:
        out[op] = {f"{x:g}": float(1 - d[f"{op}|SACN|{x:g}|n_kill_sac"].sum() / max(1, d[f"{op}|SACN|{x:g}|n_kill"].sum()))
                   for x in RHO[1:] if f"{op}|SACN|{x:g}|n_kill_sac" in d}
    need = d["need"]
    out["overflow"] = {f"{x:g}": float((need[:, :, k] > 4 * s).mean()) for k, x in enumerate(RHO[1:])}
    return out


# ---------------------------------------------------------------- link-level runs (sim_link, sim_fading, sim_size)
def base(pol):
    if pol.startswith("SAC"):
        return f"{pol}0"
    return "IL0" if pol.startswith("IL") else "T0"


def curves(d, cfg, m="dino", users=None):
    """scheme -> (n_slot, 6) slot means (over draws and the given users)."""
    out = {}
    pols = sorted({k.split("|")[1] for k in d if k.startswith(cfg + "|") and k.endswith(f"|0.32|{m}")})
    sel = (lambda x: x.mean((1, 2))) if users is None else (lambda x: x[..., users].mean((1, 2)))
    for p in pols:
        try:
            cols = [d[f"{cfg}|{base(p)}|0|{m}"]] + [d[f"{cfg}|{p}|{r:g}|{m}"] for r in RHO[1:]]
        except KeyError:
            continue
        out[p] = np.stack([sel(c) for c in cols], 1)
    return out


def analyze_cfg(d, cfg, users=None, agn=AGN_LINK):
    """Curves, supported loads (TokYield variants minus their bitmap share) and gains of one configuration; the best
    content-agnostic scheme is the best of `agn`."""
    C = curves(d, cfg, users=users)
    n = next(iter(C.values())).shape[0]
    I = boot_idx(n)
    full = {p: c.mean(0)[None] for p, c in C.items()}
    boot = {p: np.stack([c[I[b]].mean(0) for b in range(len(I))]) for p, c in C.items()}
    hdr = {p: float(d[f"{cfg}|{p}|header"]) for p in C if f"{cfg}|{p}|header" in d}
    o = {"curves": {p: v[0].tolist() for p, v in full.items()}, "targets": {}}
    if "RND" not in C:
        return o
    agn = [p for p in agn if p in C]
    for tgt, col in (("D4", 2), ("D8", 3)):
        Lf = {p: supported(full[p], full["RND"][:, col])[0] - hdr.get(p, 0.0) for p in C}
        Lb = {p: supported(boot[p], boot["RND"][:, col])[0] - hdr.get(p, 0.0) for p in C}
        best = max(agn, key=lambda p: Lf[p][0])
        agn_b = np.max(np.stack([Lb[p] for p in agn]), 0)
        t = {"L": {p: float(v[0]) for p, v in Lf.items()}, "best_agn": best}
        for p in C:
            t[p] = {"vs_agn": {"est": float(Lf[p][0] / Lf[best][0]), "ci": ci(Lb[p] / agn_b)},
                    "vs_rnd": {"est": float(Lf[p][0] / Lf["RND"][0]), "ci": ci(Lb[p] / Lb["RND"])}}
            if "SAC" in C:
                t[p]["vs_sac"] = {"est": float(Lf[p][0] / Lf["SAC"][0]), "ci": ci(Lb[p] / Lb["SAC"])}
        o["targets"][tgt] = t
    return o


def g4_cfgs(d, default="SAC-idx"):
    """analyze_cfg on every configuration of a sim_link output, with TokYield (`default`, s = 3 in index order) renamed
    to SAC, the cost-order variant to SACc (row "Cost order" of Table IV), and the bitmap share of every variant."""
    from .sim_link import header, parse_sac
    d = rename(rename(rename(rename(d, "SAC", "SACc"), "SAC0", "SACc0"), default, "SAC"), default + "0", "SAC0")
    cfgs = sorted({k.split("|")[0] for k in d if k.endswith("|meta")})
    for cfg in cfgs:
        for p in {k.split("|")[1] for k in d if k.startswith(cfg + "|")}:
            if p.startswith("SAC") and not p.endswith("0"):
                name = {"SAC": default, "SACc": "SAC"}.get(p, p)
                d[f"{cfg}|{p}|header"] = np.array(header(parse_sac(name)))
    res = {}
    for cfg in cfgs:
        if not any(k.startswith(cfg + "|") and k.endswith("|0.32|dino") for k in d):
            continue
        if cfg.startswith("e5"):
            res[cfg] = {"all": analyze_cfg(d, cfg), "mg": analyze_cfg(d, cfg, [0, 1]), "nn": analyze_cfg(d, cfg, [2, 3])}
        else:
            res[cfg] = analyze_cfg(d, cfg)
    return res


def g6_cfgs(d):
    res = {}
    cfgs = sorted({k.split("|")[0] for k in d if k.endswith("|meta")})
    for cfg in cfgs:
        if any(k.startswith(cfg + "|") and k.endswith("|0.32|dino") for k in d):
            res[cfg] = analyze_cfg(d, cfg)
            res[cfg]["meta"] = d[f"{cfg}|meta"].tolist()
    return res


def fading(d, cfg):
    """Frequency-selective fading (Table III, Fig. 6(b)): the TokYield variants share the floor of SAC-idx, SAC-idx is
    TokYield (SAC), and CH and IL-CH join the content-agnostic schemes."""
    d = dict(d)
    for v in ("SAC-idx-csi", "SAC-idx-u", "SAC-idx-csi-u"):  # the floor does not depend on the rule
        for m in ("dino", "clip", "lpips"):
            if f"{cfg}|SAC-idx0|0|{m}" in d:
                d[f"{cfg}|{v}0|0|{m}"] = d[f"{cfg}|SAC-idx0|0|{m}"]
    d = {k.replace("|SAC-idx|", "|SAC|").replace("|SAC-idx0|", "|SAC0|"): v for k, v in d.items()}
    r = analyze_cfg(d, cfg, agn=AGN_FADING)
    res = {"curves": r["curves"]}
    for tgt in ("D4", "D8"):
        t = r["targets"][tgt]
        res[tgt] = {"L": t["L"], "best_agn": t["best_agn"],
                    "G": {p: t[p]["vs_agn"] for p in ("SAC", "SAC-idx-csi", "SAC-idx-u", "SAC-idx-csi-u", "CA", "IL-CA",
                                                      "ORC") if p in t}}
    return res


def rule_summary(new, old, h):
    """Rule (17) against rule (16) in the draws of Table I (sim_rule.py): supported loads, relative difference, and the
    largest frame-level deviation of the rerun of (16) from the Table I file."""
    dev = {}
    for op in OPS:
        for k in [f"{op}|SACN0|0"] + [f"{op}|SACN|{r:g}" for r in RHO[1:]]:
            if f"{k}|dino" in new:
                dev[k] = float(np.abs(new[f"{k}|dino"] - old[f"{k}|dino"]).max())
    o = {"max_abs_frame_dev": dev}
    I = boot_idx(100)
    for op in OPS:
        cur = lambda d, p: np.stack([d[f"{op}|SACN0|0|dino"].mean((1, 2))] +
                                    [d[f"{op}|{p}|{r:g}|dino"].mean((1, 2)) for r in RHO[1:]], 1)
        C = {"N_new": cur(new, "SACN"), "U": cur(new, "SACU"), "N_old": cur(old, "SACN")}
        for p in AGN + ("RND",):
            C[p] = slot_curve(old, op, p, "dino")
        full = {p: c.mean(0)[None] for p, c in C.items()}
        boot = {p: np.stack([c[I[b]].mean(0) for b in range(len(I))]) for p, c in C.items()}
        for tgt, col in (("D4", 2), ("D8", 3)):
            Lf = {p: supported(full[p], full["RND"][:, col])[0][0] for p in C}
            Lb = {p: supported(boot[p], boot["RND"][:, col])[0] for p in C}
            for p in ("N_new", "U", "N_old"):
                Lf[p] -= h
                Lb[p] = Lb[p] - h
            best = max(AGN, key=lambda p: Lf[p])
            o[f"{op}|{tgt}"] = {
                "L_N_old": float(Lf["N_old"]), "L_N_new": float(Lf["N_new"]), "L_U": float(Lf["U"]),
                "delta": float(Lf["U"] / Lf["N_new"] - 1), "delta_ci": ci(Lb["U"] / Lb["N_new"] - 1),
                "gain_U_vs_agn": float(Lf["U"] / Lf[best]), "gain_N_vs_agn": float(Lf["N_new"] / Lf[best]),
                "best_agn": best, "curve_U": full["U"][0].tolist(), "curve_N": full["N_new"][0].tolist()}
    return o


# ---------------------------------------------------------------- all analyses of paper_results
def load(path):
    return dict(np.load(path))


def build(results):
    """All derived quantities of Section V from the folder paper_results; returns the dict saved as analysis.json."""
    R = Path(results)
    ch = json.load(open(R / "calibration" / "depth_choice.json"))
    s, h = ch["s"], ch["header"]
    res = {"depth_choice": {k: v for k, v in ch.items() if k != "table"}}
    t1 = {}
    for name in ("inv2", "coco"):
        d = load(R / "table1" / f"{name}.npz")
        t = table1(d, s, h)
        t["h"] = h
        res[f"table1_{name}"] = t1[name] = t
        res[f"factors_{name}"] = factors(t)
        res[f"spill_{name}"] = spill(d, s)
    # IMP in its own draws: its load relative to RND there, against TokYield's load relative to RND in Table I
    imp = {}
    for name, cfgs in (("inv2", ("e1_imp", "e1_imp1")), ("coco", ("e1_impc", "e1_impc1"))):
        di = load(R / "table1" / f"imp_{name}.npz")
        for cfg, op in zip(cfgs, OPS):
            o = analyze_cfg(di, cfg)
            for tgt in ("D4", "D8"):
                r_imp = o["targets"][tgt]["L"]["IMP"] / o["targets"][tgt]["L"]["RND"]
                ty = t1[name]["dino"]["ops"][op]["targets"][tgt]["vs_rnd"]["est"]
                imp[f"{name}|{op}|{tgt}"] = {"imp_vs_rnd": r_imp, "ty_vs_imp": ty / r_imp}
    res["imp"] = imp
    for g in ("e2", "e4", "e5", "e6"):
        res[g] = g4_cfgs(load(R / "link" / f"{g}.npz"))
    res["e7"] = g6_cfgs(load(R / "sizes" / "e7.npz"))
    # third images: cost sources of TokYield (lower part of Table IV, row Gain (est. costs) on ImageNetV2)
    d3 = load(R / "table1" / "third.npz")
    pols3 = ("SACN", "SACN-E", "SACN-POS", "SACN-CN", "SACN-IMP")
    third = {}
    for v in pols3:
        hv = 0.0 if v == "SACN-POS" else h  # a fixed position prior needs no bitmap
        third[v] = metric_gain(d3, "dino", hv, pols=("RND", "IL-RND", "IL-PI0", "POS"), sac=v,
                               op_list=("awgn_0.1",)).get("awgn_0.1")
    for tgt in ("D4", "D8"):
        ref = third["SACN"][tgt]["L"]["SACN"]
        for v in pols3:
            third[v][tgt]["vs_exact"] = third[v][tgt]["L"][v] / ref
    res["third"] = third
    res["coco_est"] = metric_gain(load(R / "table1" / "coco_est.npz"), "dino", h, sac="SACN-E")
    # rule (17) on AWGN, frequency-selective fading, importance measures
    res["rule"] = {name: rule_summary(load(R / "rule" / f"e2_{name}.npz"), load(R / "table1" / f"{name}.npz"), h)
                   for name in ("inv2", "coco")}
    res["fading"] = {f"bf{b}": fading(load(R / "fading" / f"e3f_bf{b}.npz"), f"f3_bf{b}") for b in ("0.1", "0.03")}
    e6 = load(R / "fading" / "e6sim.npz")
    res["importance"] = {cfg: analyze_cfg(e6, cfg) for cfg in ("e6_awgn_0.1", "e6_awgn_0.01")}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="paper_results")
    ap.add_argument("--out", default="paper_results/derived")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = build(a.results)
    json.dump(res, open(out / "analysis.json", "w"), indent=1, default=float)
    print("analysis written:", ", ".join(res))


if __name__ == "__main__":
    main()
