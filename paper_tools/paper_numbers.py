# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Every number of Tables I to V and of the text of Section V, the abstract, the introduction and the conclusion, from
paper_results/. Each entry prints the number as the paper prints it (table rows as LaTeX rows, text numbers inside
their sentence). Approximations ("about X") carry the rounding rule they satisfy.

  python paper_tools/paper_numbers.py              uses paper_results/derived/*.json
  python paper_tools/paper_numbers.py --recompute  first rebuilds paper_results/derived/ from the stored simulation
                                                   outputs with tokyield.analysis, tokyield.additivity,
                                                   tokyield.retx_select and tokyield.long_codeword_load
  --json out.json                                  also writes the entries (where, values, sentences, rule, ok)
"""
import argparse
import json
import math
import re
import subprocess
import sys

import numpy as np

import paper_common as pc
from paper_common import DS, OPS, RHO, TG, f1, f2, pct

RULE_INT = "about X% (X an integer): the value with 0 decimals equals X"
RULE_DEC = "about X (one decimal): the value with 1 decimal equals X; a range a to b: the minimum gives a, the maximum b"
entries = []


def check(where, name, values, *text):
    entries.append({"where": where, "name": name, "values": values, "text": list(text), "rule": None, "ok": True})


def claim(where, name, values, cond, rule, *text):
    entries.append({"where": where, "name": name, "values": values, "text": list(text), "rule": rule, "ok": bool(cond)})


def recompute():
    R, D = str(pc.RES), str(pc.DER)
    py = [sys.executable, "-m"]
    steps = [["tokyield.analysis", "--results", R, "--out", D],
             ["tokyield.additivity", "--results", R, "--out", f"{D}/additivity.json"],
             ["tokyield.retx_select", "--results", R, "--analysis", f"{D}/analysis.json",
              "--out", f"{D}/retx_select.json"],
             ["tokyield.long_codeword_load", "--bler", f"{R}/lc/lc_bler.json", "--fail", f"{R}/lc/lc_fail.npz",
              "--table1", f"{R}/table1", "--choice", f"{R}/calibration/depth_choice.json", "--out", f"{D}/lc_load.json"]]
    for s in steps:
        print("running", " ".join(s[:1]), flush=True)
        subprocess.run(py + s, check=True, cwd=str(pc.ROOT), stdout=subprocess.DEVNULL)


# ---------------------------------------------------------------- formulas of Section IV
def pmf(lam, amax=200):
    """Poisson probabilities q_0, ..., q_{amax-1}."""
    q = [math.exp(-lam)]
    for a in range(1, amax):
        q.append(q[-1] * lam / a)
    return q


def poisson_tail(lam, k):
    """P{A > k} for A ~ Poisson(lam), i.e., the overflow probability (20) with k = floor(U s / W)."""
    return 1 - sum(pmf(lam)[:k + 1])


def spill_frac(lam, U, P, s, W):
    """(21): expected spillover onto interleaved blocks over the expected demand."""
    q = pmf(lam)
    num = sum(max(min(W * a, U * P) - U * s, 0) * qa for a, qa in enumerate(q))
    den = sum(min(W * a, U * P) * qa for a, qa in enumerate(q))
    return num / den


def sup_load(y, dstar):
    """(8) by linear interpolation on the load grid (0.32 when never exceeded)."""
    ex = y > dstar
    if not ex.any():
        return float(RHO[-1])
    j = int(ex.argmax())
    if j == 0:
        return 0.0
    return float(RHO[j - 1] + (dstar - y[j - 1]) / (y[j] - y[j - 1]) * (RHO[j] - RHO[j - 1]))


def build():
    A = pc.derived("analysis")
    ADD = pc.derived("additivity")
    CBG = pc.derived("retx_select")["settings"]
    LC = pc.derived("lc_load")["cells"]
    TIMING = pc.js("timing/timing.json")
    G1 = pc.js("validation/importance_check.json")
    INV2, COCO = pc.npz("costs/tables_inv2_second.npz"), pc.npz("costs/tables_coco.npz")
    THIRD = pc.npz("costs/tables_inv2_third.npz")
    LCB = pc.js("lc/lc_bler.json")["curves"]
    LCF = pc.npz("lc/lc_fail.npz")
    RULE = A["rule"]
    E3F = {b: pc.npz(f"fading/e3f_bf{b}.npz") for b in ("0.1", "0.03")}
    IMPM = A["importance"]
    AGN = ("RND", "PRP", "SPR", "POS", "IL-RND", "IL-PRP", "PI0", "IL-PI0")

    def t1(ds, op, tg):
        return A[f"table1_{ds}"]["dino"]["ops"][op]["targets"][tg]

    def L(ds, op, tg):
        return {k: v["est"] for k, v in t1(ds, op, tg)["L"].items()}

    def e3_loads(b):
        d, cfg = E3F[b], f"f3_bf{b}"
        pols = sorted(k.split("|")[1] for k in d if k.startswith(cfg + "|") and k.endswith("|0.32|dino"))

        def floor(p):
            return "SAC-idx0" if p.startswith("SAC") else ("IL0" if p.startswith("IL") else "T0")

        cur = {p: np.array([d[f"{cfg}|{floor(p)}|0|dino"].mean()] + [d[f"{cfg}|{p}|{r:g}|dino"].mean() for r in RHO[1:]])
               for p in pols}
        hdr = {p: float(d[f"{cfg}|{p}|header"]) for p in pols if f"{cfg}|{p}|header" in d}
        loads = {t: {p: sup_load(cur[p], cur["RND"][col]) - hdr.get(p, 0.0) for p in pols}
                 for t, col in (("D4", 2), ("D8", 3))}
        return loads, cur

    def agn_ratio(T, sac="SAC", agn=("RND", "POS", "IL-RND", "IL-PI0")):
        Lt = T["L"]
        return Lt[sac] / max(Lt[x] for x in agn if x in Lt)

    # ------------------------------------------------------------ images and repair-cost concentration
    n2, nc, n3 = len(INV2["idx"]), len(COCO["idx"]), len(THIRD["idx"])
    td = INV2["t_dino"]
    S18 = 3 * 6
    NB = td.shape[1]

    def share18(t, k=S18):
        s = np.sort(t, 1)
        return (s[:, :k].sum(1) / t.sum(1)).mean()

    sh_i, sh_c, sh_k = share18(INV2["t_dino"]), share18(COCO["t_dino"]), share18(INV2["k_dino"])
    sel = np.argsort(INV2["t_clip"], 1, kind="stable")[:, :S18]
    sh_sel = (np.take_along_axis(td, sel, 1).sum(1) / td.sum(1)).mean()
    kap_i, kap_c = INV2["k_dino"].mean() / td.mean(), COCO["k_dino"].mean() / COCO["t_dino"].mean()
    imp_ca = [G1["k"][str(j)]["IMP_over_CA"] for j in (2, 4, 8)]
    cur = A["table1_inv2"]["dino"]["ops"]["awgn_0.1"]["curves"]
    cur1 = A["table1_inv2"]["dino"]["ops"]["awgn_0.01"]["curves"]
    th = A["third"]

    def third_ratio(v, t):
        Lt = th[v][t]["L"]
        return Lt[v] / max(Lt[x] for x in ("RND", "IL-RND", "IL-PI0", "POS"))

    e3r = [third_ratio("SACN-E", t) for t in TG]
    ce = A["coco_est"]
    cer = {op: [ce[op][t]["L"]["SACN-E"] / max(ce[op][t]["L"][x] for x in AGN) for t in TG] for op in OPS}
    est10 = e3r + cer["awgn_0.1"]
    h = A["table1_inv2"]["h"]
    e2, e4, e7 = A["e2"], A["e4"], A["e7"]
    e6t = A["e6"]["e6"]["targets"]

    def ab(key, t):
        return e6t[t]["L"][key] / e6t[t]["L"]["SAC"]

    check("V-A", "image counts", (n2, nc, n3), f"uses {n2} ImageNetV2 images",
          f"the second images of {n2} classes, and {nc} COCO images", f"evaluated on the third images of the same {n3} classes")
    check("I", "18 cheapest of 48 code blocks carry 6% of the repair cost", (pct(sh_i, 2), S18, NB),
          f"Among the {NB} code blocks of a frame, the {S18} cheapest carry {pct(sh_i)}\\% of the total repair cost")
    claim("V-B", "Fig. 3(a): 18 cheapest tiles about 6% on both data sets, interleaved blocks about 17%",
          (pct(sh_i, 2), pct(sh_c, 2), pct(sh_k, 2), pct(S18 / NB, 1)),
          pct(sh_i) == "6" and pct(sh_c) == "6" and pct(sh_k) == "17", RULE_INT,
          f"the {S18} cheapest tiles, i.e., {pct(S18 / NB, 1)}\\% of a frame, carry only about 6\\% of the total repair cost",
          f"its {S18} cheapest blocks carry about 17\\% of the total cost")
    check("IV-A", "tiles of lowest BS-side cost: 37.5% of the tokens, 11.6% of the repair cost",
          (pct(S18 / NB, 1), pct(sh_sel, 1)),
          f"hold {pct(S18 / NB, 1)}\\% of the tokens but {pct(sh_sel, 1)}\\% of the total repair cost")
    check("IV-A", "kappa of ImageNetV2 and COCO", (f2(kap_i), f2(kap_c)), f"$\\kappa$ is {f2(kap_i)} and {f2(kap_c)}, respectively")
    check("I, V-B", "occlusion importance against BS-side cost, k = 2, 4, 8", [f1(v) for v in imp_ca],
          f"preempting the code blocks of lowest importance causes from {f1(min(imp_ca))} to {f1(max(imp_ca))} times the damage "
          "of preempting those of lowest repair cost",
          f"on {G1['n_images']} ImageNetV2 images, preempting the tiles of lowest occlusion importance causes from "
          f"{f1(min(imp_ca))} to {f1(max(imp_ca))} times the damage of preempting the tiles of lowest BS-side cost")
    compared = ("RND", "PRP", "SPR", "POS", "IL-RND", "IL-PRP", "PI", "IL-PI", "CH", "IL-CH", "PI-CBG", "IL-PI-CBG",
                "LC", "IMP", "CA", "IL-CA", "CA-ORC")
    check("V-A", "compared schemes", len(compared), f"We compare TokYield with the following {len(compared)} schemes in four classes")
    check("I, III", "192 passes of the exact costs (K N, K = 4, N = 48)", 4 * 48,
          "whereas the exact computation takes 192 passes", "$KN=192$ passes per frame",
          "$KN$ passes of the generative model with $K=4$")
    check("I", "interleaving lowers the background damage by 23%", pct(1 - cur["IL-RND"][0] / cur["RND"][0]),
          f"token interleaving lowers the damage of the background errors by {pct(1 - cur['IL-RND'][0] / cur['RND'][0])}\\% but equalizes")
    check("I, IV-A", "overflow (20) at 20% for s = 1, 2, 3",
          [pct(poisson_tail(0.2 * 4 * 48 / 12, (4 * s) // 2), 1) for s in (1, 2, 3)],
          f"the demand exceeds these blocks with a probability of {pct(poisson_tail(3.2, 2), 1)}\\% at the URLLC load of 20\\%",
          "overflows with probability " + ", ".join(pct(poisson_tail(3.2, (4 * s) // 2), 1) + "\\%" for s in (1, 2)) +
          f", and {pct(poisson_tail(3.2, 6), 1)}\\%")
    sp = [pct(spill_frac(3.2, 4, 8, s, 2), 1) for s in (1, 2, 3)]
    check("IV-A", "spillover fractions (21)", sp, f"spillover fractions of {sp[0]}\\%, {sp[1]}\\%, and {sp[2]}\\%")

    # ------------------------------------------------------------ Table I
    rows = {"RND": "RND", "POS": "POS", "IL-RND": "IL-RND", "IL-PI": "IL-PI0", "CA": "CA", "IL-CA": "IL-CA",
            "TokYield": "SAC", "CA-ORC (oracle)": "ORC"}
    for row, key in rows.items():
        cells = [f1(100 * L(ds, op, t)[key]) for ds in DS for op in OPS for t in TG]
        if row == "TokYield":
            phrase = "TokYield & " + " & ".join(f"\\textbf{{{x}}}" for x in cells) + " \\\\"
        else:
            phrase = f"{row} & " + " & ".join(cells) + " \\\\"
        check("Table I", f"row {row}", cells, phrase)
    imp_rows = [f1(A["imp"][f"{ds}|{op}|{t}"]["imp_vs_rnd"] * (4 if t == "D4" else 8)) for ds in DS for op in OPS for t in TG]
    check("Table I", "row IMP (load relative to RND in its own draws)", imp_rows,
          "IMP$^\\dagger$ & " + " & ".join(imp_rows) + " \\\\")
    lc_set1 = [f1(100 * LC[f"{ds}|{op}|{t}|set1"]["L_LC_best"]) for ds in DS for op in OPS for t in TG]
    check("Table I", "row LC (NR preemption indication)", lc_set1, "LC & " + " & ".join(lc_set1) + " \\\\")
    lc_exact = [f1(100 * LC[f"{ds}|{op}|{t}|exact"]["L_LC_best"]) for ds in DS for op in OPS for t in TG]
    check("Table I", "row LC, exact erasure", lc_exact, "LC, exact erasure$^\\S$ & " + " & ".join(lc_exact) + " \\\\")
    r_lc = [LC[f"{ds}|{op}|{t}|set1"]["L_TY"] / LC[f"{ds}|{op}|{t}|set1"]["L_LC_best"] for ds in DS for op in OPS for t in TG]
    check("I, V-C", "TokYield against LC", (f1(min(r_lc)), f1(max(r_lc))),
          f"TokYield also supports from {f1(min(r_lc))} to {f1(max(r_lc))} times the load of LC",
          f"and from {f1(min(r_lc))} to {f1(max(r_lc))} times that of a single long codeword with the preemption indication of NR")
    two_marks = []
    for op in OPS:
        cv = LCB[f"C1|{op}|erase"]
        f, p = np.array(cv.get("f_all", cv["f"])), np.maximum.accumulate(np.array(cv.get("p_all", cv["p"])))
        two_marks.append(float(np.interp(2 / 6, f, p)))
    whole = [float(LCF[f"{ds}|C1|0|dino"].mean()) for ds in DS]
    claim("V-C", "two marks exceed the erasure tolerance of LC (block error rate 1 at f = 1/3), lost codeword damage > 0.9",
          ([f"{x:.3f}" for x in two_marks], [f"{x:.3f}" for x in whole]), min(two_marks) >= 0.999 and min(whole) > 0.9,
          "block error rate of C = 1 at the erased fraction 1/3 at least 0.999 at both points; damage of a lost frame > 0.9",
          "each mark of the indication erases one sixth of the codeword of a marked user, two marks exceed its erasure "
          "tolerance, and a failed codeword loses the whole frame")
    gain = [f2(t1(ds, op, t)["vs_agn"]["est"]) for ds in DS for op in OPS for t in TG]
    check("Table I", "row Gain", gain, "Gain & " + " & ".join(gain) + " \\\\")
    gl = [f2(A[f"table1_{ds}"]["lpips"]["ops"][op]["targets"][t]["vs_agn"]["est"]) for ds in DS for op in OPS for t in TG]
    check("Table I", "row Gain (LPIPS)", gl, "Gain (LPIPS) & " + " & ".join(gl) + " \\\\")
    glv = [A[f"table1_{ds}"]["lpips"]["ops"][op]["targets"][t]["vs_agn"]["est"] for ds in DS for op in OPS for t in TG]
    check("V-C", "LPIPS gains", (f2(min(glv)), f2(max(glv))),
          f"and TokYield supports from {f2(min(glv))} to {f2(max(glv))} times the load of the best content-agnostic scheme")
    g10 = [t1(ds, "awgn_0.1", t)["vs_agn"]["est"] for ds in DS for t in TG]
    a10, b10 = f2(min(g10)), f2(max(g10))
    check("abstract, I, V-C, VI", "gain at p0 = 10%", (a10, b10),
          f"TokYield supports from {a10} to {b10} times the URLLC load of the best content-agnostic scheme, and from",
          f"TokYield supports from {a10} to {b10} times the URLLC load of the best content-agnostic scheme. It also supports",
          f"and from {a10} to {b10} times that of the best content-agnostic scheme",
          f"TokYield supported from {a10} to {b10} times the URLLC load of the best content-agnostic scheme at the same semantic quality")
    cis = [t1(ds, "awgn_0.1", t)["vs_agn"]["ci"] for ds in DS for t in TG]
    check("Table I note", "95% intervals of Gain at p0 = 10%", (f2(min(x[0] for x in cis)), f2(max(x[1] for x in cis))),
          f"At $p_0=10\\%$, the 95\\% confidence intervals of Gain lie between {f2(min(x[0] for x in cis))} and "
          f"{f2(max(x[1] for x in cis))}")
    g1p = [t1(ds, "awgn_0.01", t)["vs_agn"]["est"] for ds in DS for t in TG]
    check("V-C", "gain at p0 = 1%", (f2(min(g1p)), f2(max(g1p))),
          f"At $p_0=1\\%$, the latter ratio ranges from {f2(min(g1p))} to {f2(max(g1p))}")
    vr = [t1(ds, "awgn_0.1", t)["vs_rnd"]["est"] for ds in DS for t in TG]
    check("V-C", "TokYield against RND at 10%", (f2(min(vr)), f2(max(vr))),
          f"TokYield supports from {f2(min(vr))} to {f2(max(vr))} times the load of RND and from")
    vca = [t1(ds, "awgn_0.1", t)["vs"]["CA"]["est"] for ds in DS for t in TG]
    vil = [t1(ds, "awgn_0.1", t)["vs"]["IL-CA"]["est"] for ds in DS for t in TG]
    check("V-C", "TokYield against CA and IL-CA", (f2(min(vca)), f2(max(vca)), f2(min(vil)), f2(max(vil))),
          f"from {f2(min(vca))} to {f2(max(vca))} times the load of CA and from {f2(min(vil))} to {f2(max(vil))} times that of IL-CA")
    iv = [A["imp"][f"{ds}|{op}|{t}"]["imp_vs_rnd"] for ds in DS for op in OPS for t in TG]
    ti10 = [A["imp"][f"{ds}|awgn_0.1|{t}"]["ty_vs_imp"] for ds in DS for t in TG]
    ti1 = [A["imp"][f"{ds}|awgn_0.01|{t}"]["ty_vs_imp"] for ds in DS for t in TG]
    check("I, V-C", "IMP against RND, TokYield against IMP",
          (f2(min(iv)), f2(max(iv)), f2(min(ti10)), f2(max(ti10)), f2(min(ti1)), f2(max(ti1))),
          f"IMP supports from {f2(min(iv))} to {f2(max(iv))} times the load of RND",
          f"TokYield supports from {f2(min(ti10))} to {f2(max(ti10))} times the load of IMP at $p_0=10\\%$ and from "
          f"{f2(min(ti1))} to {f2(max(ti1))} times at $p_0=1\\%$",
          f"It also supports from {f2(min(ti10))} to {f2(max(ti10))} times the load of importance-based puncturing")
    r_att = [IMPM[f"e6_{op}"]["targets"][t]["L"]["SAC-idx"] / IMPM[f"e6_{op}"]["targets"][t]["L"]["IMP-att"] for op in OPS for t in TG]
    r_ig = [IMPM[f"e6_{op}"]["targets"][t]["L"]["SAC-idx"] / IMPM[f"e6_{op}"]["targets"][t]["L"]["IMP-ig"] for op in OPS for t in TG]
    r_e6 = r_att + r_ig
    check("V-C", "TokYield against puncturing by attention rollout and integrated gradients",
          (f2(min(r_att)), f2(max(r_att)), f2(min(r_ig)), f2(max(r_ig)), f2(min(r_e6)), f2(max(r_e6))),
          f"TokYield supports from {f2(min(r_e6))} to {f2(max(r_e6))} times the load of puncturing by them")
    r68, r18 = cur["RND"][3] / cur["RND"][0] - 1, cur["SAC"][3] / cur["SAC"][0] - 1
    check("I", "random preemption of 8% raises the damage by 68%", pct(r68, 1),
          f"random preemption of 8\\% of the eMBB resources raises the semantic damage by {pct(r68)}\\% over that under the "
          "background errors of the channel alone")
    claim("V-C", "Fig. 4(a): RND about 68% and TokYield about 18% above their background damage at 8%",
          (pct(r68, 1), pct(r18, 1)), pct(r68) == "68" and pct(r18) == "18", RULE_INT,
          "the damage of RND exceeds the background damage of the spatial layout by about 68\\%, whereas that of TokYield "
          "exceeds its own background damage by about 18\\%")
    r40 = 1 - cur["SAC"][4] / cur["IL-RND"][4]
    claim("V-C", "Fig. 4(a): TokYield about 39% below IL-RND at 16%", pct(r40, 1), pct(r40) == "39", RULE_INT,
          "At the load of 16\\%, the damage of TokYield is about 39\\% below that of IL-RND")
    fig4 = ("RND", "POS", "IL-RND", "CA", "IL-CA")
    sm10 = [bool(cur["SAC"][i] < min(cur[p][i] for p in fig4)) for i in range(6)]
    sm1 = [bool(cur1["SAC"][i] < min(cur1[p][i] for p in fig4)) for i in range(6)]
    claim("V-C", "Fig. 4: TokYield has the smallest damage among the non-oracle schemes",
          {"p0=10%": sm10, "p0=1%": sm1}, all(sm10) and all(sm1[1:]),
          "TokYield below RND, POS, IL-RND, CA, IL-CA at the six loads (p0 = 10%) and at the loads from 2% (p0 = 1%)",
          "has the smallest damage among the schemes without oracle knowledge at every load",
          "TokYield again has the smallest damage among the schemes without oracle knowledge at every URLLC load from 2\\% on")
    above = [bool(cur["CA"][i] > cur["IL-RND"][i]) for i in range(6)]
    claim("V-C", "Fig. 4(a): CA drops below IL-RND only beyond a load between 4% and 8%", above,
          above == [True, True, True, False, False, False], "CA above IL-RND at 0, 2, 4% and below it at 8, 16, 32%",
          "drops below IL-RND only beyond a load between 4\\% and 8\\%")
    g_ilca, g_ilrnd = cur["IL-CA"][5] - cur["IL-CA"][4], cur["IL-RND"][5] - cur["IL-RND"][4]
    claim("V-C", "Fig. 4(a): IL-CA starts at the interleaved floor and grows faster than IL-RND beyond 16%",
          (f"{cur['IL-CA'][0]:.5f}", f"{cur['IL-RND'][0]:.5f}", f"{g_ilca:.4f}", f"{g_ilrnd:.4f}"),
          abs(cur["IL-CA"][0] - cur["IL-RND"][0]) < 1e-12 and g_ilca > g_ilrnd,
          "IL-CA(0) = IL-RND(0) and the rise from 16% to 32% of IL-CA exceeds that of IL-RND",
          "IL-CA starts low but grows faster than IL-RND beyond the load of 16\\%")
    lead = []
    for ds in DS:
        for op in OPS:
            for t in TG:
                Lc = L(ds, op, t)
                best = max(AGN, key=lambda p: Lc[p])
                lead.append(f1(100 * Lc["IL-RND"]) == f1(100 * Lc[best]) if op == "awgn_0.1" else best == "POS")
    claim("V-C", "best content-agnostic scheme: IL-RND (leads or ties at 10%) or POS (leads at 1%)", lead, all(lead),
          "at 10% IL-RND equals the maximum over A at the table precision; at 1% POS is the maximum over A",
          "In all eight cases, the best content-agnostic scheme is IL-RND, which leads or ties at $p_0=10\\%$, or POS, "
          "which leads at $p_0=1\\%$")
    big = []
    for ds in DS:
        for op in OPS:
            for t in TG:
                Lc = L(ds, op, t)
                others = [Lc[p] for p in ("RND", "POS", "IL-RND", "IL-PI0", "CA", "IL-CA")]
                others.append(LC[f"{ds}|{op}|{t}|set1"]["L_LC_best"])
                others.append(A["imp"][f"{ds}|{op}|{t}"]["imp_vs_rnd"] * (0.04 if t == "D4" else 0.08))
                big.append(bool(Lc["SAC"] > max(others)))
    claim("Table I", "caption: TokYield has the largest load outside the two reference rows", big, all(big),
          "TokYield above RND, POS, IL-RND, IL-PI, LC, IMP, CA, IL-CA in each of the eight columns",
          "With the Largest Load Outside the Two Reference Rows in Bold")

    # ------------------------------------------------------------ Table II
    for sch, key in (("CA", "CA"), ("IL-CA", "IL-CA"), ("TokYield", "SAC")):
        bg = [f2(A[f"factors_{ds}"][t][key]["background"]) for ds in DS for t in TG]
        sl = [f2(A[f"factors_{ds}"][t][key]["slope"]) for ds in DS for t in TG]
        check("Table II", sch, (bg, sl), "Background & " + " & ".join(bg) + " \\\\", "Slope & " + " & ".join(sl) + " \\\\")

    # ------------------------------------------------------------ CBG retransmission
    def q(ds, op, tg, m):
        return CBG[f"{ds}|{op}|{tg}"]["Q"][m]

    rand10 = [q(ds, "awgn_0.1", t, "random") for ds in DS for t in TG]
    rand1 = [q(ds, "awgn_0.01", t, "random") for ds in DS for t in TG]
    bs10 = [q(ds, "awgn_0.1", t, "bs") for ds in DS for t in TG]
    bs1 = [q(ds, "awgn_0.01", t, "bs") for ds in DS for t in TG]
    dev = max(abs(CBG[s]["Q"]["random"] - CBG[s]["analysis_random_Q"]) for s in CBG)
    claim("V-D", "random frame selection equals the closed form of (26) and (27)", f"{dev:.1e}", dev < 1e-9,
          "largest deviation below 1e-9")
    check("abstract, I, VI", "standard CBG retransmission needs 85% to 92% more", (pct(min(rand10) - 1), pct(max(rand10) - 1)),
          f"Standard code block group retransmission needs from {pct(min(rand10) - 1)}\\% to {pct(max(rand10) - 1)}\\% more resources for this quality",
          f"from {pct(min(rand10) - 1)}\\% to {pct(max(rand10) - 1)}\\% more resources to reach the quality of TokYield",
          f"Standard CBG retransmission needed from {pct(min(rand10) - 1)}\\% to {pct(max(rand10) - 1)}\\% more resources for the same quality")
    check("I, VI", "cost-selected CBG retransmission needs 66% to 76% more", (pct(min(bs10) - 1), pct(max(bs10) - 1)),
          f"and from {pct(min(bs10) - 1)}\\% to {pct(max(bs10) - 1)}\\% more when the BS selects the retransmitted frames by their "
          "estimated damage reduction",
          f"and from {pct(min(bs10) - 1)}\\% to {pct(max(bs10) - 1)}\\% more when the BS selected the retransmitted frames by their "
          "estimated damage reduction")
    check("V-D", "Q at 10% and 1%", (f2(min(rand10)), f2(max(rand10)), f2(min(rand1)), f2(max(rand1))),
          f"lies between {f2(min(rand10))} and {f2(max(rand10))} at $p_0=10\\%$", f"between {f2(min(rand1))} and {f2(max(rand1))} at $p_0=1\\%$")
    check("V-D", "Q_sel at 10% and 1%", (f2(min(bs10)), f2(max(bs10)), f2(min(bs1)), f2(max(bs1))),
          f"$Q_{{\\rm sel}}$ lies between {f2(min(bs10))} and {f2(max(bs10))} at $p_0=10\\%$ and between {f2(min(bs1))} and {f2(max(bs1))} at $p_0=1\\%$")
    qc = [f2(q(ds, op, t, "random")) for ds in DS for op in OPS for t in TG]
    qs = [f2(q(ds, op, t, "bs")) for ds in DS for op in OPS for t in TG]
    better = all(abs(CBG[k]["Q"][m] - min(CBG[k]["per_layout"][lay][m] for lay in ("tiles", "keyed"))) < 1e-12
                 for k in CBG for m in ("random", "bs"))
    claim("Table I", "rows Q and Q_sel (the better of PI-CBG and IL-PI-CBG)", (qc, qs), better,
          "each Q equals the smaller of the two layouts (tiles = PI-CBG, keyed = IL-PI-CBG)",
          "$Q$ & " + " & ".join(qc) + " \\\\", "$Q_{\\rm sel}$ & " + " & ".join(qs) + " \\\\",
          "The rows $Q$ and $Q_{\\rm sel}$ of Table~\\ref{tab:main} show the resource ratios of the better of the two schemes in every case")
    s8 = CBG["inv2|awgn_0.1|D8"]
    t8 = t1("inv2", "awgn_0.1", "D8")
    pl = t8["PI"]["per_layout"]
    nu = s8["per_layout"]["keyed"]["nu"]
    same = (abs(nu - s8["per_layout"]["tiles"]["nu"]) < 1e-12 and abs(s8["rho_s"] - t8["L"]["SAC"]["est"]) < 1e-9
            and abs(pl["keyed"]["r_full"] - nu) < 1e-9)
    claim("I, V-D", "CBGs with a preempted block cover 30.5% of the eMBB resources at 22.8%",
          (f1(100 * nu), f1(100 * s8["rho_s"]), f"{nu:.4f}", f"{s8['rho_s']:.4f}"), same,
          "nu equal in both layouts, rho_TY equals the Table I TokYield load (ImageNetV2, 10%, D*_8)",
          f"the CBGs to be retransmitted cover {f1(100 * nu)}\\% of the eMBB resources at a URLLC load of {f1(100 * s8['rho_s'])}\\%",
          f"At the load of {f1(100 * s8['rho_s'])}\\% that TokYield supports, the CBGs that contain preempted blocks cover "
          f"{f1(100 * nu)}\\% of the eMBB resources")
    extra = s8["per_layout"]["keyed"]["retx"]["random"]
    claim("V-D", "IL-PI-CBG needs about 22% in addition at 22.8%", (pct(extra, 1), s8["best_layout"]),
          pct(extra) == "22" and s8["best_layout"]["random"] == "keyed", RULE_INT + "; IL-PI-CBG is the better layout",
          "At this load, IL-PI-CBG, the better of the two, needs about 22\\% of the eMBB resources in addition to the URLLC traffic")
    on = (f1(100 * t8["L"]["PI0"]["est"]), f1(100 * t8["L"]["IL-PI0"]["est"]))
    claim("V-D", "PI-CBG and IL-PI-CBG need no extra resources up to about 5.5% and 9.5%", on, on == ("5.5", "9.5"),
          RULE_DEC, "need no extra resources up to the loads of about 5.5\\% and 9.5\\%, respectively")
    wait = (pct(pl["keyed"]["f"] * pl["keyed"]["frames_full"]), pct(pl["tiles"]["f"] * pl["tiles"]["frames_full"]))
    claim("V-D", "frames waiting one round trip at rho_TY: about 40% (IL-PI-CBG) and 45% (PI-CBG)",
          (pct(pl["keyed"]["f"] * pl["keyed"]["frames_full"], 1), pct(pl["tiles"]["f"] * pl["tiles"]["frames_full"], 1)),
          wait == ("40", "45"), RULE_INT, "they reach about 40\\% and 45\\% of the frames for IL-PI-CBG and PI-CBG, respectively")
    rho = s8["rho_s"]
    slope = {}
    for lay, onset in (("tiles", t8["L"]["PI0"]["est"]), ("keyed", t8["L"]["IL-PI0"]["est"])):
        slope[lay] = (rho + s8["per_layout"][lay]["retx"]["random"] - onset) / (rho - onset)
    claim("V-D", "Fig. 5(a): beyond the onset the resources grow more than twice as fast as the URLLC load",
          {k: f"{v:.2f}" for k, v in slope.items()}, all(v > 2 for v in slope.values()),
          "average slope from the onset load to rho_TY above 2 for both layouts",
          "their resources grow more than twice as fast as the URLLC load")

    # ------------------------------------------------------------ cost estimator and Table V
    cells = [f2(e3r[0]), f2(e3r[1]), "$-$", "$-$"] + [f2(x) for op in OPS for x in cer[op]]
    check("Table I", "row Gain (est. costs)", cells, "Gain (est. costs)$^\\ddagger$ & " + " & ".join(cells) + " \\\\",
          "$^\\ddagger$Estimated costs, on the third images for ImageNetV2")
    check("abstract, I, V-F, VI", "gain with the estimated costs at 10%", (f2(min(est10)), f2(max(est10))),
          f"and from {f2(min(est10))} to {f2(max(est10))} times with the estimated costs",
          f"With the estimated costs, TokYield supports from {f2(min(est10))} to {f2(max(est10))} times the load of the best content-agnostic scheme",
          f"The row Gain (est. costs) of Table~\\ref{{tab:main}} shows that, with the estimated costs, TokYield supports from "
          f"{f2(min(est10))} to {f2(max(est10))} times the load of the best content-agnostic scheme at $p_0=10\\%$",
          f"With the estimated costs, this ratio ranged from {f2(min(est10))} to {f2(max(est10))}")
    ratio_t = TIMING["estimator_ms_b16"] / TIMING["exact_ms_per_frame"]
    check("abstract, I, V-F, VI", "estimator time relative to the exact costs", pct(ratio_t, 1),
          f"in {pct(ratio_t, 1)}\\% of the exact time", f"The estimator takes {pct(ratio_t, 1)}\\% of the exact computation time",
          f"The estimator takes {pct(ratio_t, 1)}\\% of the time of the exact costs",
          f"which reduced the computation time to {pct(ratio_t, 1)}\\% of the exact computation")
    check("Table V", "times", (f"{TIMING['exact_ms_per_frame'] / 1000:.2f}", f1(TIMING["estimator_ms_b16"]),
                              f"{TIMING['layout_ms_cpu']:.2f}", f1(1000 * TIMING["sort_ms_cpu_per_minislot"]),
                              f1(TIMING["repair_ms_b16"])),
          f"& 192 & {TIMING['exact_ms_per_frame'] / 1000:.2f} s", f"& 4 & {f1(TIMING['estimator_ms_b16'])} ms",
          f"& 0 & {TIMING['layout_ms_cpu']:.2f} ms", f"& 0 & {f1(1000 * TIMING['sort_ms_cpu_per_minislot'])} $\\mu$s",
          f"& 4 & {f1(TIMING['repair_ms_b16'])} ms")
    lay_pre = TIMING["layout_ms_cpu"] + 6 * TIMING["sort_ms_cpu_per_minislot"]
    claim("V-F", "estimator faster than one repair; layout plus six mini-slots of preemption under 1 ms",
          (f1(TIMING["estimator_ms_b16"]), f1(TIMING["repair_ms_b16"]), f"{lay_pre:.3f} ms"),
          TIMING["estimator_ms_b16"] < TIMING["repair_ms_b16"] and lay_pre < 1.0,
          "estimator time < repair time (batch 16) and layout + 6 x preemption per mini-slot < 1 ms",
          "and less time than one repair at the receiver", "The layout and the preemption take less than 1 ms")
    re_map, re_blk = 2 * (48 + 16), 48 * (14 * 12 + 16)
    check("I, III-D, V-A", "bitmap share h of (18)", (pct(h, 2), re_map, re_blk, pct(re_map / re_blk, 2)),
          f"A bitmap that takes {pct(h, 2)}\\% of the resources of a frame", f"(\\ref{{eq:h}}) gives $h={pct(re_map / re_blk, 2)}\\%$",
          f"deducts the bitmap overhead $h={pct(h, 2)}\\%$")
    h_cost = (1 / 2) * (S18 * 6 + 16) / ((1 / 4) * 48 * (14 * 12 + 16))
    check("III-D, Table IV", "cost order of the sacrificial tiles: h = 2.81% at s = 3, 108 index bits",
          (pct(h_cost, 2), S18 * 6), f"$h={pct(h_cost, 2)}\\%$ at $s=3$", f"Cost order, {S18 * 6}-bit indices",
          f"which needs the {S18 * 6}-bit indices")
    ch = A["depth_choice"]
    claim("V-A", "depth s = 3 selected on the first images, index order, h deducted",
          (ch["s"], ch["order"], f"{ch['header']:.6f}", A["table1_inv2"]["dino"]["s"]),
          ch["s"] == 3 and A["table1_inv2"]["dino"]["s"] == 3 and abs(ch["header"] - h) < 1e-12,
          "depth_choice: s = 3, index order, header = h",
          "\\textbf{TokYield} uses the depth $s=3$ selected on the first images of the classes")

    # ------------------------------------------------------------ Table IV
    for row, key in (("Depth $s=1$", "SAC-s1-idx"), ("Depth $s=2$", "SAC-s2-idx"), ("Depth $s=4$", "SAC-s4-idx"),
                     ("Non-adjacent tiles", "SAC-sep-idx"), ("Cost order, 108-bit indices", "SACc"),
                     ("No interleaving", "SAC-noil-idx"), ("Random order of preemption", "SAC-idx-rord"),
                     ("Repair costs (\\ref{eq:repaircost}), oracle", "SAC-orc-idx")):
        vals = [f2(ab(key, t)) for t in TG]
        check("Table IV", row, vals, f"{row} & {vals[0]} & {vals[1]} \\\\")
    for row, key in (("Cost estimator", "SACN-E"), ("Nearest-neighbor copying costs", "SACN-CN"),
                     ("Occlusion importance", "SACN-IMP"), ("Position prior", "SACN-POS")):
        vals = [f2(th[key][t]["vs_exact"]) for t in TG]
        check("Table IV", row, vals, f"{row} & {vals[0]} & {vals[1]} \\\\")
    na = [pct(ab("SAC-sep-idx", t)) for t in TG]
    check("V-F", "non-adjacent tiles", na, f"the non-adjacent tiles support {na[0]}\\% and {na[1]}\\% of the load")
    cn_w = [pct(th["SACN-CN"][t]["vs_exact"]) for t in TG]
    check("V-F", "nearest-neighbor copying costs", cn_w, f"TokYield keeps {cn_w[0]}\\% and {cn_w[1]}\\% of its load")
    imp_w = [pct(th["SACN-IMP"][t]["vs_exact"]) for t in TG]
    check("V-F", "occlusion importance as costs", imp_w, f"support {imp_w[0]}\\% and {imp_w[1]}\\% of the load of TokYield")
    v3 = [ab(k, t) for k in ("SAC-sep-idx", "SAC-noil-idx", "SAC-idx-rord") for t in TG]
    check("V-F", "non-adjacent tiles, no interleaving and random order", (pct(min(v3)), pct(max(v3))),
          f"reduce the load to between {pct(min(v3))}\\% and {pct(max(v3))}\\% of that of TokYield")
    co = [pct(ab("SACc", t)) for t in TG]
    check("V-F", "cost order with 108-bit indices", co,
          f"supports {co[0]}\\% and {co[1]}\\% of the load of TokYield. This demonstrates that the cheapest tiles")
    dv = {k: [f"{ab(k, t):.4f}" for t in TG] for k in ("SAC-s1-idx", "SAC-s2-idx", "SAC-s4-idx")}
    claim("V-F", "the depth s = 3 also supports the largest load on the second images", dv,
          all(ab(k, t) < 1 for k in dv for t in TG), "depths 1, 2, 4 below s = 3 at both targets",
          "the depth $s=3$ that the calibration images select also supports the largest load on these images")
    claim("V-F", "a smaller depth loses most at D*_8", dv,
          ab("SAC-s1-idx", "D8") < ab("SAC-s1-idx", "D4") and ab("SAC-s2-idx", "D8") < ab("SAC-s2-idx", "D4"),
          "for s = 1 and s = 2 the ratio at D*_8 is below that at D*_4", "a smaller depth loses most at $D^\\star_8$")
    bgd = A["e6"]["e6"]["curves"]
    seq = [f"{bgd[k][0]:.4f}" for k in ("SAC-s1-idx", "SAC-s2-idx", "SAC", "SAC-s4-idx")]
    claim("V-F", "a larger depth raises the background damage", seq, bgd["SAC-s4-idx"][0] > bgd["SAC"][0],
          "zero-load damage of s = 4 above that of s = 3", "and a larger depth raises the background damage")
    ep = [pct(th[k][t]["vs_exact"]) for k in ("SACN-E", "SACN-POS") for t in TG]
    check("V-F", "cost estimator and position prior against the exact costs", ep,
          f"the cost estimator supports {ep[0]}\\% and {ep[1]}\\% of the load of TokYield with the exact costs, whereas the "
          f"position prior used as the costs supports only {ep[2]}\\% and {ep[3]}\\%")

    # ------------------------------------------------------------ validation (V-B)
    ov = A["spill_inv2"]["overflow"]
    spm = A["spill_inv2"]["awgn_0.1"]
    diffs = {}
    for r in ("0.16", "0.32"):
        lam = float(r) * 4 * 48 / 12
        diffs[f"overflow@{r}"] = 100 * abs(ov[r] - poisson_tail(lam, 6))
        diffs[f"spill@{r}"] = 100 * abs(spm[r] - spill_frac(lam, 4, 8, 3, 2))
    claim("V-B", "simulated overflow and spillover within one percentage point of (20) and (21) at 16% and 32%",
          ({k: f"{v:.2f} pp" for k, v in diffs.items()}, f"max {max(diffs.values()):.2f} pp"), max(diffs.values()) < 1.0,
          "largest absolute difference of the four pairs below 1 percentage point",
          "the simulated overflow probability and spillover fraction stay within one percentage point of "
          "(\\ref{eq:overflow}) and (\\ref{eq:spill})")
    ad = ADD["additive"]
    err = {sch: 100 * abs(ad[sch]["0.08"]["ratio"] - 1) for sch in ("IL-RND", "SAC")}
    claim("V-B", "additive prediction of IL-RND and TokYield at 8%", {k: f"{v:.2f}%" for k, v in err.items()},
          err["IL-RND"] <= 3 and err["SAC"] <= 2, "relative errors at most 3% (IL-RND) and 2% (TokYield)",
          "At the load of 8\\%, (\\ref{eq:decomp}) predicts the damages of IL-RND and TokYield within 3\\% and 2\\%, respectively")
    dl = [abs(RULE[ds][f"{op}|{t}"]["L_U"] / RULE[ds][f"{op}|{t}"]["L_N_new"] - 1) for ds in DS for op in OPS for t in TG]
    same = all(abs(RULE[ds][f"{op}|{t}"]["L_N_new"] - L(ds, op, t)["SAC"]) < 2e-4 for ds in DS for op in OPS for t in TG)
    claim("IV-A, V-B", "rules (17) and (16) differ by less than 2% in the eight cases of Table I", (pct(max(dl), 2), same),
          same and max(dl) < 0.02, "largest relative difference below 2% and the rerun of (16) equals Table I",
          "the loads supported by the two rules differ by less than 2\\%",
          "(\\ref{eq:csi}) supports a load within 2\\% of that of (\\ref{eq:rule}) in all eight cases of Table~\\ref{tab:main}")
    bg_il, bg_ty = 1 - cur["IL-RND"][0] / cur["RND"][0], 1 - cur["SAC"][0] / cur["RND"][0]
    claim("V-B", "background damage of the interleaved layout and TokYield about 23% and 24% below the spatial layout",
          (pct(bg_il, 1), pct(bg_ty, 1)), pct(bg_il) == "23" and pct(bg_ty) == "24", RULE_INT,
          "the background damages of the interleaved layout and TokYield are about 23\\% and 24\\% below that of the spatial layout")
    ctd, ckd, ctc = INV2["t_dino"], INV2["k_dino"], INV2["t_clip"]
    csel = np.take_along_axis(ctd, np.argsort(ctc, 1)[:, :S18], 1).sum(1)
    kap_u = ckd.sum(1) / ctd.sum(1)
    pred = {"T": 0.1 * ctd.sum(1).mean(), "IL": 0.1 * ckd.sum(1).mean(), "TY": (0.1 * (csel + kap_u * (ctd.sum(1) - csel))).mean()}
    meas = {"T": cur["RND"][0], "IL": cur["IL-RND"][0], "TY": cur["SAC"][0]}
    er = {k: abs(meas[k] / pred[k] - 1) for k in pred}
    mx = max(er["IL"], er["TY"])
    claim("V-B", "Fig. 3(b): prediction errs by at most about 4% (interleaved, TokYield), spatial exceeds it by about 16%",
          {k: f"{100 * v:.1f}%" for k, v in er.items()}, int(pct(mx)) <= 4 and pct(er["T"]) == "16" and meas["T"] > pred["T"],
          RULE_INT + " (larger of the two errors at most 4, spatial error 16 with measured above predicted)",
          "The prediction errs by at most about 4\\% for the interleaved layout and TokYield",
          "the measured damage exceeds the prediction by about 16\\%")
    claim("IV-A", "the additive approximation predicts scattered losses within 4%, adjacent tiles exceed it by 16%",
          {k: f"{100 * v:.1f}%" for k, v in er.items()}, mx <= 0.04 and pct(er["T"]) == "16" and meas["T"] > pred["T"],
          "larger error of interleaved and TokYield at most 4%; spatial error with 0 decimals equals 16, measured above predicted",
          "this approximation predicts the background damage of scattered losses within 4\\%, whereas adjacent tiles that fail "
          "together exceed it by 16\\%")

    # ------------------------------------------------------------ robustness (V-E, Table III)
    f6 = {t: [agn_ratio(e2[f"e2_a{a}"]["targets"][t]) for a in ("0.003", "0.03", "0.3")] +
          [t1("inv2", op, t)["vs_agn"]["est"] for op in OPS] for t in TG}
    claim("V-E", "Fig. 6(a): gain about 1.5 to 1.9 at D*_8", (f2(min(f6["D8"])), f2(max(f6["D8"]))),
          f1(min(f6["D8"])) == "1.5" and f1(max(f6["D8"])) == "1.9", RULE_DEC,
          "Its gain over the best content-agnostic scheme ranges from about 1.5 to 1.9")
    pts = [("0.3%", e2["e2_a0.003"]["targets"]["D8"]["L"]), ("1%", L("inv2", "awgn_0.01", "D8")),
           ("3%", e2["e2_a0.03"]["targets"]["D8"]["L"]), ("10%", L("inv2", "awgn_0.1", "D8")),
           ("30%", e2["e2_a0.3"]["targets"]["D8"]["L"])]
    lg = {nm: bool(Lc["SAC"] > max(Lc[p] for p in ("RND", "POS", "IL-RND", "CA", "IL-CA"))) for nm, Lc in pts}
    claim("V-E", "Fig. 6(a): TokYield supports the largest load among the non-oracle schemes at every block error rate", lg,
          all(lg.values()), "TokYield above RND, POS, IL-RND, CA, IL-CA at D*_8 for 0.3, 1, 3, 10, 30%",
          "TokYield supports the largest load among the schemes without oracle knowledge at every block error rate")
    best = {nm: max(("RND", "POS", "IL-RND"), key=lambda p: Lc[p]) for nm, Lc in pts}
    claim("V-E", "Fig. 6(a): the best content-agnostic scheme switches from POS to IL-RND between 3% and 10%", best,
          [best[k] for k in ("0.3%", "1%", "3%", "10%", "30%")] == ["POS", "POS", "POS", "IL-RND", "IL-RND"],
          "best of RND, POS, IL-RND at D*_8 is POS at 0.3, 1, 3% and IL-RND at 10, 30%",
          "The best content-agnostic scheme switches from POS to IL-RND between 3\\% and 10\\%")
    L30 = dict(pts)["30%"]
    claim("V-E", "Fig. 6(a): CA-ORC falls below TokYield at 30%", (f1(100 * L30["ORC"]), f1(100 * L30["SAC"])),
          L30["ORC"] < L30["SAC"], "CA-ORC below TokYield at D*_8 at the block error rate of 30%",
          "falls below TokYield at the block error rate of 30\\%")

    def bf_sp(cv, col=3):
        return (cv["RND"][col] - cv["RND"][0]) / (cv["RND"][col] - cv["IL-RND"][0])

    bfe = {"0.3": bf_sp(e2["e2_a0.003"]["curves"]), "1": bf_sp(cur1), "3": bf_sp(e2["e2_a0.03"]["curves"]),
           "10": bf_sp(cur), "30": bf_sp(e2["e2_a0.3"]["curves"])}
    claim("V-E", "background factor of the spatial layout close to one up to 3%, well below one at 10% and 30%",
          {k: f"{v:.3f}" for k, v in bfe.items()},
          min(bfe[k] for k in ("0.3", "1", "3")) >= 0.90 and max(bfe["10"], bfe["30"]) <= 0.80,
          "close to one: at least 0.90 at 0.3, 1, 3%; well below one: at most 0.80 at 10 and 30% (D*_8)",
          "is close to one at block error rates up to 3\\% and well below one at 10\\% and 30\\%")
    AGN6 = ("RND", "POS", "IL-RND", "IL-PI0", "CH", "IL-CH")
    l1, c1 = e3_loads("0.1")
    l3, _ = e3_loads("0.03")
    best1 = {t: max(AGN6, key=lambda p: l1[t][p]) for t in TG}
    g_csi = [l1[t]["SAC-idx-csi-u"] / l1[t][best1[t]] for t in TG]
    g_csi3 = [l3[t]["SAC-idx-csi-u"] / max(l3[t][p] for p in AGN6) for t in TG]
    low8 = all(c1["SAC-idx-csi-u"][i] < min(v[i] for p, v in c1.items() if p not in ("SAC-idx-csi-u", "ORC")) for i in (3, 4, 5))
    claim("V-E", "Fig. 6(b): IL-CH best at both targets, TokYield-CSI smallest damage among the non-oracle schemes from 8%",
          (best1, [f2(x) for x in g_csi], low8), all(b == "IL-CH" for b in best1.values()) and low8,
          "best of RND, POS, IL-RND, IL-PI, CH, IL-CH is IL-CH at D*_4 and D*_8; TokYield-CSI below every other non-oracle "
          "curve at 8, 16, 32%",
          "the content-agnostic schemes in the figure are RND and IL-CH, the best of them at both targets",
          "From the load of 8\\% on, TokYield-CSI with (\\ref{eq:csi}) has the smallest damage among the schemes without oracle knowledge")
    check("V-E", "TokYield-CSI under frequency-selective fading", ([f2(x) for x in g_csi], [f2(x) for x in g_csi3]),
          f"which is {f2(g_csi[0])} and {f2(g_csi[1])} at the average block error rate of 10\\% and {f2(g_csi3[0])} and {f2(g_csi3[1])} at 3\\%")
    fad_csi = g_csi + g_csi3
    check("I", "TokYield-CSI range", (f2(min(fad_csi)), f2(max(fad_csi))),
          f"supports from {f2(min(fad_csi))} to {f2(max(fad_csi))} times this load")
    pol_csi = "SAC-idx-csi-u"   # no s<k> token: the default depth of parse_sac in sim_link.py
    m_def = re.search(r'o = \{"s": (\d+)', (pc.ROOT / "tokyield" / "sim_link.py").read_text())
    s_tok = [int(tk[1:]) for tk in pol_csi.split("-")[1:] if re.fullmatch(r"s\d+", tk)]
    s_fad = s_tok[0] if s_tok else (int(m_def.group(1)) if m_def else -1)
    hdr_fad = {b: float(E3F[b].get(f"f3_bf{b}|{pol_csi}|header", np.nan)) for b in E3F}
    claim("Table III", "depth of TokYield-CSI in the fading runs", (s_fad, {b: f"{v:.6f}" for b, v in hdr_fad.items()}),
          s_fad == 3 and all(abs(v - 2 * (48 + 16) / (48 * 184)) < 1e-12 for v in hdr_fad.values()),
          "default depth 3 of parse_sac and the 48-bit bitmap in the stored header", "Depth $s$ & ")
    size = {"N=24": "e7_n24", "N=96": "e7_n96", "T=4": "e7_t4", "T=8": "e7_t8", "T=12": "e7_t12"}
    r7 = {nm: [agn_ratio(e7[k]["targets"][t]) for t in TG] for nm, k in size.items()}
    r7["N=48"] = [agn_ratio(e2["e2_a0.1"]["targets"][t]) for t in TG]
    order = ("N=24", "N=48", "N=96", "T=4", "T=8", "T=12")
    depth = [str(e7[size[nm]]["meta"][7]) if nm != "N=48" else "3" for nm in order]
    row_s = depth + [str(s_fad), str(s_fad)]
    row4 = [f2(r7[nm][0]) for nm in order] + [f2(g_csi[0]), f2(g_csi3[0])]
    row8 = [f2(r7[nm][1]) for nm in order] + [f2(g_csi[1]), f2(g_csi3[1])]
    check("Table III", "depths and gains", (row_s, row4, row8), "Depth $s$ & " + " & ".join(row_s) + " \\\\",
          "$D^\\star_4$ & " + " & ".join(row4) + " \\\\", "$D^\\star_8$ & " + " & ".join(row8) + " \\\\")
    a7 = [x for nm in order for x in r7[nm]]
    check("V-E", "Table III range", (f2(min(a7)), f2(max(a7))),
          f"in every setting, from {f2(min(a7))} to {f2(max(a7))} times the load of the best content-agnostic scheme")
    big7 = all(e7[k]["targets"][t]["L"]["SAC"] > max(e7[k]["targets"][t]["L"][x] for x in ("RND", "POS", "IL-RND", "IL-PI0", "CA"))
               for k in size.values() for t in TG) and all(
        e2["e2_a0.1"]["targets"][t]["L"]["SAC"] > max(e2["e2_a0.1"]["targets"][t]["L"][x] for x in ("RND", "POS", "IL-RND", "IL-PI0", "CA"))
        for t in TG)
    claim("V-E", "Table III: larger load than RND, POS, IL-RND, IL-PI and CA in every setting", big7, big7,
          "TokYield above the five schemes at both targets in the six AWGN settings",
          "a larger load than RND, POS, IL-RND, IL-PI, and CA in every setting")
    shn = []
    for f, k in (("sizes/tables_n24.npz", 9), (None, S18), ("sizes/tables_n96.npz", 36)):
        t = pc.npz(f)["t_dino"] if f is not None else td
        shn.append(share18(t, k))
    gr = [[r7[nm][i] for nm in ("N=24", "N=48", "N=96")] for i in range(2)]
    claim("V-E", "the gain grows as the code blocks become shorter, the repair cost concentrates on fewer tiles",
          ([pct(x, 1) for x in shn], [[f2(x) for x in g] for g in gr]),
          shn[0] > shn[1] > shn[2] and all(g[0] < g[1] < g[2] for g in gr),
          "gain at both targets increasing from N = 24 to 48 to 96, cost share of the cheapest 37.5% of the tiles decreasing",
          "The gain grows as the code blocks become shorter, since the repair cost concentrates on fewer tiles as the tiles become smaller")
    f7 = {t: [agn_ratio(e4[k]["targets"][t]) for k in ("e4_u2", "e4_u8", "e4_w1", "e4_w4")] +
          [agn_ratio(e2["e2_a0.1"]["targets"][t])] for t in TG}
    claim("V-E", "Fig. 7(a): gain about 2.0 to 2.5 at D*_4 and about 1.7 to 1.9 at D*_8",
          (f2(min(f7["D4"])), f2(max(f7["D4"])), f2(min(f7["D8"])), f2(max(f7["D8"]))),
          (f1(min(f7["D4"])), f1(max(f7["D4"])), f1(min(f7["D8"])), f1(max(f7["D8"]))) == ("2.0", "2.5", "1.7", "1.9"), RULE_DEC,
          "The gain is about 2.0 to 2.5 at $D^\\star_4$ and about 1.7 to 1.9 at $D^\\star_8$")
    gu = {t: [agn_ratio(e4["e4_u2"]["targets"][t]), agn_ratio(e2["e2_a0.1"]["targets"][t]), agn_ratio(e4["e4_u8"]["targets"][t])]
          for t in TG}
    claim("V-E", "Fig. 7(a): the gain grows with the number of users", {t: [f2(x) for x in v] for t, v in gu.items()},
          all(v[0] < v[1] < v[2] for v in gu.values()), "gain increasing from U = 2 to 4 to 8 at both targets",
          "and it grows with the number of users")
    ov23 = [pct(poisson_tail(0.23 * U * 48 / 12, (3 * U) // 2), 1) for U in (2, 4, 8)]
    check("V-E", "overflow at 23% for U = 2 and U = 8", ov23, f"falls from {ov23[0]}\\% for $U=2$ to {ov23[2]}\\% for $U=8$")
    allr = f6["D4"] + f6["D8"] + [x for t in TG for x in f7[t]] + a7
    check("I", "range over all varied settings", (f2(min(allr)), f2(max(allr))),
          f"Over these settings, TokYield supports from {f2(min(allr))} to {f2(max(allr))} times the load of the best content-agnostic scheme")
    e5 = A["e5"]["e5_het"]
    smaller = all(e5["all"]["curves"]["SAC"][i] < min(e5["all"]["curves"][x][i] for x in ("RND", "POS", "IL-RND", "CA")) for i in range(6))
    claim("V-E", "Fig. 7(b): smaller damage than RND, POS, IL-RND, CA at every load", smaller, smaller,
          "TokYield curve below the four curves at the six loads",
          "TokYield has a smaller average damage than RND, POS, IL-RND, and CA at every load")

    # ------------------------------------------------------------ Sections III and IV
    check("III-D", "about 2% of the passes (4 of 192)", pct(4 / 192), f"about {pct(4 / 192)}\\% of them")
    claim("IV-A", "about one ninth of the background term of the spatial layout", f"{1 / sh_sel:.2f}",
          round(1 / sh_sel) == 9, "1 / 0.116 rounds to 9", "about one ninth of the background term")
    w0 = poisson_tail(0.2 * 4 * 48 / (6 * 2), (4 * 3) // 2)

    def depth_rule(U, N, T, W):
        return next(s for s in range(1, N // T) if poisson_tail(0.2 * U * N / (T * W), (U * s) // W) <= w0 + 1e-15)

    rule = [depth_rule(4, 24, 6, 1), depth_rule(4, 48, 6, 2), depth_rule(4, 96, 6, 4), depth_rule(4, 48, 4, 2),
            depth_rule(4, 48, 8, 2), depth_rule(4, 48, 12, 2)]
    claim("IV-A, V-E", "depth rule from (20) with the default overflow 4.5% gives the Table III depths",
          (pct(w0, 2), rule, depth), [str(x) for x in rule] == depth, "rule depths equal the depths of the six AWGN columns",
          f"does not exceed its default value of {pct(w0, 1)}\\%", "the depth follows the overflow rule of the previous section",
          "Depth $s$ & " + " & ".join(str(x) for x in rule) + " & ")
    fi = A["factors_inv2"]
    fac = {p: [A[f"factors_{ds}"][t][p] for ds in DS for t in TG] for p in ("CA", "IL-CA", "SAC")}
    check("V-C", "CA slope and background factors at D*_4 on ImageNetV2",
          (f2(fi["D4"]["CA"]["slope"]), f2(fi["D4"]["CA"]["background"]), f2(fi["D4"]["CA"]["ratio"])),
          f"slope factor of {f2(fi['D4']['CA']['slope'])} at $D^\\star_4$, but its background factor of "
          f"{f2(fi['D4']['CA']['background'])} lowers its load ratio to {f2(fi['D4']['CA']['ratio'])}")
    ilsl = [x["slope"] for x in fac["IL-CA"]]
    claim("V-C", "IL-CA background factor one, slope 1.38 to 1.64",
          ([f2(x["background"]) for x in fac["IL-CA"]], f2(min(ilsl)), f2(max(ilsl))),
          all(f2(x["background"]) == "1.00" for x in fac["IL-CA"]), "IL-CA background factors 1.00 in the four cases",
          f"limits its slope factor to between {f2(min(ilsl))} and {f2(max(ilsl))}")
    tbg, tsl = [x["background"] for x in fac["SAC"]], [x["slope"] for x in fac["SAC"]]
    largest = all(fac["SAC"][i]["ratio"] > max(fac["CA"][i]["ratio"], fac["IL-CA"][i]["ratio"]) for i in range(4))
    claim("V-C", "TokYield background and slope factors, largest product", (f2(min(tbg)), f2(max(tbg)), f2(min(tsl)), f2(max(tsl))),
          largest, "TokYield load ratio above those of CA and IL-CA in the four cases",
          f"a background factor between {f2(min(tbg))} and {f2(max(tbg))} and a slope factor between {f2(min(tsl))} and "
          f"{f2(max(tsl))}, and the product")
    check("IV-C", "CBGs of six blocks with a failed block at p0 = 10%", pct(1 - 0.9 ** 6, 1),
          f"$1-(1-p_0)^6={pct(1 - 0.9 ** 6, 1)}\\%$ of the CBGs of six blocks at $p_0=10\\%$")
    check("V-G", "damage of TokYield in the visual example", f"{pc.npz('visual/visual.npz')['51|SAC|dino']:.3f}",
          f"{float(pc.npz('visual/visual.npz')['51|SAC|dino']):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.recompute:
        recompute()
    build()
    for e in entries:
        print(f"[{e['where']}] {e['name']}" + (f"  (rule: {e['rule']}; {'holds' if e['ok'] else 'NOT MET'})" if e["rule"] else ""))
        print(f"    values: {e['values']}")
        for t in e["text"]:
            print(f"    {t}")
    n_rule = sum(1 for e in entries if e["rule"])
    print(f"\n{len(entries)} entries, {n_rule} with a rounding or qualitative rule, "
          f"{sum(1 for e in entries if e['rule'] and not e['ok'])} rules not met")
    if a.json:
        json.dump(entries, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
