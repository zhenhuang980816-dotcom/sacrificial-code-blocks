# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Result figures of the paper (Figs. 3 to 8) from paper_results/ and paper_results/derived/analysis.json.

  fig3  (a) cumulative repair-cost share of the tiles (ImageNetV2, COCO) and of the interleaved blocks,
        (b) background damage of the three layouts at p0 = 10 %, measured and predicted by (19)      -> cost_a, cost_b
  fig4  semantic damage versus URLLC load on ImageNetV2, (a) p0 = 10 %, (b) p0 = 1 %              -> damage_inv2_*
  fig5  CBG retransmission at D*_8, (a) resources, (b) frames waiting one round trip              -> retx_inv2_*
  fig6  (a) supported load versus the block error rate, (b) damage under frequency-selective fading -> robust_*
  fig7  (a) gain for 2 to 8 users and 1 to 4 blocks per packet, (b) heterogeneous receivers       -> scale_*
  fig8  visual example (frame 51 of the second images, p0 = 10 %, load 16 %)                       -> visual_a, visual_b

FIGDIR=figures python paper_tools/figures.py [fig3 fig4 ...]
python paper_tools/figures.py --data figure_data.json        (the plotted numbers only, no drawing)
"""
import argparse
import json
from pathlib import Path

import numpy as np

import paper_common as pc
from tokyield.analysis import pi_q, supported

RHO = pc.RHO
LAB = {"RND": "RND", "POS": "POS", "IL-RND": "IL-RND", "CA": "CA", "IL-CA": "IL-CA", "SAC": "TokYield", "ORC": "CA-ORC",
       "IMP": "IMP", "CH": "CH", "IL-CH": "IL-CH", "SAC-CSI": "TokYield-CSI", "PRP": "PRP", "IL-PI0": "IL-PI",
       "PI0": "PI"}


def styles():
    import paper_style
    C = paper_style.COLORS
    return {"RND": (C["rnd"], "o", "-"), "POS": (C["pos"], "^", "-"), "IL-RND": (C["ilrnd"], "s", "-"),
            "CA": (C["ca"], "D", "-"), "IL-CA": (C["ilca"], "v", "-"), "SAC": (C["ty"], "o", "-"),
            "ORC": ("#000000", None, "--"), "PRP": (C["prp"], "<", "-"), "IL-PI0": (C["pi"], ">", "-"),
            "IMP": ("#8C510A", "P", "-"), "CH": ("#7F7F7F", "x", "-"), "IL-CH": ("#B07AA1", "*", "-"),
            "SAC-CSI": (C["ty"], "s", "-.")}


def mark(ax, pol, x, y, **kw):
    col, mk, ls = styles()[pol]
    filled = pol in ("SAC", "SAC-CSI")
    return ax.plot(x, y, ls, color=col, marker=mk, ms=3.0 if not filled else 3.2, lw=1.0 if mk else 0.8,
                   mfc=col if filled else "white", mec=col, label=LAB[pol], **kw)[0]


def link_cfgs():
    """the link-level configurations of analysis.json, keyed by configuration, TokYield as SAC"""
    j = pc.derived("analysis")
    out = {}
    for g in ("e2", "e4", "e6", "e5"):
        out.update(j.get(g, {}))
    return out


# ---------------------------------------------------------------- data of the figures
def data_fig3():
    x = np.arange(1, 49) / 48
    lor = {}
    for name, f, key in (("Tiles, ImageNetV2", "costs/tables_inv2_second.npz", "t_dino"),
                         ("Tiles, COCO", "costs/tables_coco.npz", "t_dino"),
                         ("Interleaved", "costs/tables_inv2_second.npz", "k_dino")):
        td = pc.npz(f)[key]
        srt = np.sort(td, 1)
        cum = np.cumsum(srt, 1) / srt.sum(1, keepdims=True)
        lor[name] = np.r_[0, cum.mean(0)].tolist()
    tn = pc.npz("costs/tables_inv2_second.npz")
    td, kd, tc = tn["t_dino"], tn["k_dino"], tn["t_clip"]
    p0 = 0.1
    sel = np.argsort(tc, 1)[:, :18]
    sac_part = np.take_along_axis(td, sel, 1).sum(1)
    rest = 1 - sac_part / td.sum(1)
    pred = {"Spatial": p0 * td.sum(1).mean(), "Interleaved": p0 * kd.sum(1).mean(),
            "TokYield": (p0 * (sac_part + 48 * kd.mean(1) * rest)).mean()}
    dl = pc.table1_files("inv2")
    meas = {"Spatial": float(dl["awgn_0.1|T0|0|dino"].mean()), "Interleaved": float(dl["awgn_0.1|IL0|0|dino"].mean()),
            "TokYield": float(dl["awgn_0.1|SAC0|0|dino"].mean())}
    return {"x": np.r_[0, x].tolist(), "lorenz": lor, "pred": {k: float(v) for k, v in pred.items()}, "meas": meas}


FIG4_POLS = ("RND", "POS", "IL-RND", "CA", "IL-CA", "ORC", "SAC")


def data_fig4(ds="inv2"):
    d = pc.table1_files(ds)
    return {op: {pol: pc.curve(d, op, pol).tolist() for pol in FIG4_POLS} for op in ("awgn_0.1", "awgn_0.01")}


def data_fig5(ds="inv2", col=3):
    d = pc.table1_files(ds)
    op = "awgn_0.1"
    dstar = pc.curve(d, op, "RND")[col]
    h = pc.js("calibration/depth_choice.json")["header"]
    grid = np.linspace(0.0, 0.32, 129)
    sac = pc.curve(d, op, "SAC")
    L_ty = supported(sac[None], np.array([dstar]))[0][0] - h
    out = {"grid": grid.tolist(), "L_ty": float(L_ty), "dstar": float(dstar), "h": h}
    for lay, p0, p1 in (("tiles", "PI0", "PI1"), ("keyed", "IL-PI0", "IL-PI1")):
        D0, D1 = pc.curve(d, op, p0), pc.curve(d, op, p1)
        rr = np.r_[0, [d[f"{op}|{p1}|{r:g}|n_retx"].mean() / 48 for r in RHO[1:]]]
        fr = np.r_[0, [(d[f"{op}|{p1}|{r:g}|n_retx"] > 0).mean() for r in RHO[1:]]]
        q, f, rs, *_ = pi_q(np.tile(D0, (len(grid), 1)), np.tile(D1, (len(grid), 1)), np.tile(rr, (len(grid), 1)),
                            grid, np.full(len(grid), dstar), 0.0)
        tot = grid + rs
        fin = np.isfinite(q)
        out[lay] = {"resources": np.where(fin, tot, np.nan).tolist(), "waiting": (f * np.interp(grid, RHO, fr)).tolist()}
    return out


def e3f_curves(b="0.1"):
    """mean damage curves under frequency-selective fading; the zero-load point of a scheme is its layout's floor"""
    d = pc.npz(f"fading/e3f_bf{b}.npz")
    cfg = f"f3_bf{b}"

    def floor(pol):
        return "SAC-idx0" if pol.startswith("SAC") else ("IL0" if pol.startswith("IL") else "T0")

    out = {}
    for pol in ("RND", "POS", "IL-RND", "IL-PI0", "CH", "IL-CH", "CA", "IL-CA", "ORC", "SAC-idx", "SAC-idx-csi-u"):
        cols = [d[f"{cfg}|{floor(pol)}|0|dino"]] + [d[f"{cfg}|{pol}|{r:g}|dino"] for r in RHO[1:]]
        out[pol] = np.array([c.mean() for c in cols])
    return out


FIG6_PTS = [("e2_a0.003", 0.3), ("awgn_0.01", 1.0), ("e2_a0.03", 3.0), ("awgn_0.1", 10.0), ("e2_a0.3", 30.0)]


def data_fig6(tgt="D8"):
    M = link_cfgs()
    c1 = pc.derived("analysis")["table1_inv2"]["dino"]["ops"]
    a = {}
    for pol in FIG4_POLS:
        xs, ys = [], []
        for key, x in FIG6_PTS:
            if key.startswith("e2"):
                L = M[key]["targets"][tgt]["L"].get(pol)
            else:
                L = c1[key]["targets"][tgt]["L"][pol]["est"]
            if L is None:
                continue
            xs.append(x)
            ys.append(L * 100)
        a[pol] = {"x": xs, "y": ys}
    cv = e3f_curves("0.1")
    b = {pol: cv[key].tolist() for pol, key in (("RND", "RND"), ("IL-CH", "IL-CH"), ("CA", "CA"), ("IL-CA", "IL-CA"),
                                                 ("ORC", "ORC"), ("SAC", "SAC-idx"), ("SAC-CSI", "SAC-idx-csi-u"))}
    return {"a": a, "b": b}


FIG7_CFGS = [("e4_u2", "$U=2$"), ("e2_a0.1", "$U=4$"), ("e4_u8", "$U=8$"), ("e4_w1", "$W=1$"), ("e4_w4", "$W=4$")]


def data_fig7():
    M = link_cfgs()
    a = {tgt: [M[key]["targets"][tgt]["SAC"]["vs_agn"] for key, _ in FIG7_CFGS] for tgt in ("D4", "D8")}
    cv = M["e5_het"]["all"]["curves"]
    b = {pol: cv[pol] for pol in ("RND", "POS", "IL-RND", "CA", "SAC")}
    return {"a": a, "b": b}


def data_fig8(row=51):
    a = pc.npz("visual/visual.npz")
    return {p: float(a[f"{row}|{p}|dino"]) for p in ("RND", "IL-RND", "CA", "SAC")}


# ---------------------------------------------------------------- drawing
def fig3():
    import paper_style as st
    st.setup()
    C = st.COLORS
    D = data_fig3()
    fa, a = st.panel()
    for name, col, ls in (("Tiles, ImageNetV2", C["ca"], "-"), ("Tiles, COCO", C["ca"], "--"),
                          ("Interleaved", C["ilrnd"], "-")):
        a.plot(D["x"], D["lorenz"][name], ls, color=col, lw=1.0, label=name)
    a.plot([0, 1], [0, 1], ":", color="#A6A6A6", lw=0.8)
    a.axvline(18 / 48, color="#A6A6A6", lw=0.5, ls="--")
    a.set_xlabel("Fraction of blocks (cheapest first)")
    a.set_ylabel("Fraction of total repair cost")
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.legend(loc="upper left")
    fb, b = st.panel()
    xs = np.arange(3)
    w = 0.36
    keys = ("Spatial", "Interleaved", "TokYield")
    b.bar(xs - w / 2, [D["meas"][k] for k in keys], w, color=[C["ca"], C["ilrnd"], C["ty"]], label="Measured")
    b.bar(xs + w / 2, [D["pred"][k] for k in keys], w, color="white", edgecolor=[C["ca"], C["ilrnd"], C["ty"]],
          hatch="////", lw=0.6, label="Additive model")
    b.set_xticks(xs)
    b.set_xticklabels(keys)
    b.set_ylabel("Background damage")
    b.set_ylim(0, 0.036)
    leg = b.legend(loc="upper right")
    for hd in leg.legend_handles:
        hd.set_edgecolor("#4D4D4D")
    st.save_panels([fa, fb], "cost", 3.487, 1.55)
    return D


def fig4(ds="inv2"):
    import paper_style as st
    st.setup()
    D = data_fig4(ds)
    figs, handles = [], []
    for op in ("awgn_0.1", "awgn_0.01"):
        f, ax = st.panel()
        handles = [mark(ax, pol, RHO * 100, D[op][pol]) for pol in FIG4_POLS]
        ax.set_xlabel("URLLC load (%)")
        ax.set_ylabel("Semantic damage")
        ax.set_xlim(0, 33)
        figs.append(f)
    c = st.save_panels(figs, f"damage_{ds}", 3.487, 1.65)
    st.save_legend_col(handles, [hd.get_label() for hd in handles], f"damage_{ds}", 4, c, columnspacing=0.8,
                       handlelength=1.6, handletextpad=0.4)
    return D


def fig5(ds="inv2"):
    import paper_style as st
    st.setup()
    C = st.COLORS
    D = data_fig5(ds)
    grid, h, L_ty = np.array(D["grid"]), D["h"], D["L_ty"]
    fa, a = st.panel()
    fb, b = st.panel()
    a.plot(grid * 100, grid * 100, ":", color=C["rnd"], lw=0.8, label="URLLC only")
    ok = grid <= L_ty + 1e-9
    a.plot(grid[ok] * 100, (grid[ok] + h) * 100, "-", color=C["ty"], lw=1.2, label="TokYield")
    for lay, cc in (("tiles", C["pi"]), ("keyed", "#C2A5CF")):
        tot = np.array(D[lay]["resources"])
        fin = np.isfinite(tot)
        name = "PI-CBG" if lay == "tiles" else "IL-PI-CBG"
        a.plot(grid[fin] * 100, tot[fin] * 100, "-", color=cc, lw=1.0, label=name)
        b.plot(grid * 100, np.array(D[lay]["waiting"]) * 100, "-", color=cc, lw=1.0, label=name)
    a.axvline(L_ty * 100, color="#A6A6A6", lw=0.5, ls="--")
    a.set_xlabel("URLLC load (%)")
    a.set_ylabel("Resources at $D^\\star_8$ (%)")
    a.set_xlim(0, 32)
    a.set_ylim(0, 60)
    b.set_xlabel("URLLC load (%)")
    b.set_ylabel("Waiting frames (%)")
    b.set_xlim(0, 32)
    b.set_ylim(0, 60)
    handles, labels = a.get_legend_handles_labels()
    c = st.save_panels([fa, fb], f"retx_{ds}", 3.487, 1.55)
    st.save_legend_col(handles, labels, f"retx_{ds}", 4, c, columnspacing=0.8, handlelength=1.6, handletextpad=0.4)
    return D


def fig6(tgt="D8"):
    import paper_style as st
    st.setup()
    D = data_fig6(tgt)
    fa, a = st.panel()
    handles = [mark(a, pol, D["a"][pol]["x"], D["a"][pol]["y"]) for pol in FIG4_POLS]
    st.logx(a, [0.3, 1, 3, 10, 30], (0.25, 36))
    a.set_xlabel("Block error rate $p_0$ (%)")
    a.set_ylabel("Supported load at $D^\\star_8$ (%)" if tgt == "D8" else "Supported load at $D^\\star_4$ (%)")
    fb, b = st.panel()
    hb = {pol: mark(b, pol, RHO * 100, D["b"][pol]) for pol in D["b"]}
    ha = {hd.get_label(): hd for hd in handles}
    handles = [ha[LAB[p]] for p in ("RND", "POS", "IL-RND")] + [hb["IL-CH"]] + \
        [ha[LAB[p]] for p in ("CA", "IL-CA", "ORC", "SAC")] + [hb["SAC-CSI"]]
    b.set_xlabel("URLLC load (%)")
    b.set_ylabel("Semantic damage")
    b.set_xlim(0, 33)
    c = st.save_panels([fa, fb], "robust", 3.487, 1.65)
    st.save_legend_col(handles, [hd.get_label() for hd in handles], "robust", 5, c, columnspacing=0.8,
                       handlelength=1.6, handletextpad=0.4)
    return D


def fig7():
    import paper_style as st
    st.setup()
    C = st.COLORS
    D = data_fig7()
    fa, a = st.panel()
    xs = np.arange(len(FIG7_CFGS))
    w = 0.36
    for k, (tgt, col) in enumerate((("D4", C["ty"]), ("D8", "#E7A3A9"))):
        vals = [x["est"] for x in D["a"][tgt]]
        lo = [x["est"] - x["ci"][0] for x in D["a"][tgt]]
        hi = [x["ci"][1] - x["est"] for x in D["a"][tgt]]
        a.bar(xs + (k - 0.5) * w, vals, w, color=col, yerr=[lo, hi], error_kw={"lw": 0.5, "capsize": 1.2},
              label=f"$D^\\star_{tgt[1]}$")
    a.axhline(1.0, color="#7F7F7F", lw=0.5)
    a.set_xticks(xs)
    a.set_xticklabels([n for _, n in FIG7_CFGS])
    a.set_ylabel("Gain in supported load")
    a.set_ylim(0, 3.6)
    a.set_yticks([0, 1, 2, 3])
    a.legend(loc="upper center", ncol=2)
    fb, b = st.panel()
    for pol, cv in D["b"].items():
        mark(b, pol, RHO * 100, cv)
    b.set_xlabel("URLLC load (%)")
    b.set_ylabel("Semantic damage")
    b.set_xlim(0, 33)
    b.legend(loc="upper left")
    st.save_panels([fa, fb], "scale", 3.487, 1.65)
    return D


def fig8(row=51):
    """where the losses land for one frame at 16 % load and p0 = 10 %, two rows saved as 600-dpi PNG files: visual_a
    (erased tokens in red, scheme names above) and visual_b (repaired images, damages below)"""
    import matplotlib.pyplot as plt
    from PIL import Image
    import paper_style as st
    st.setup()
    A = pc.RES / "visual"
    a = pc.npz("visual/visual.npz")
    clean = np.asarray(Image.open(A / f"img{row}_clean.png").convert("RGB")).astype(float)
    pols = ("RND", "IL-RND", "CA", "SAC")
    out = Path(st.FIG)
    out.mkdir(parents=True, exist_ok=True)
    for tag in ("a", "b"):
        fig, axes = plt.subplots(1, 4, figsize=(3.487, 1.0 if tag == "a" else 0.98))
        for c, pol in enumerate(pols):
            if tag == "a":
                kn = a[f"{row}|{pol}|known"].reshape(24, 24)
                mask = np.kron(~kn, np.ones((16, 16), bool))
                img = clean * 0.45 + 255 * 0.55 * 0.15
                img[mask] = np.array([200.0, 30.0, 40.0])
                axes[c].imshow(img.clip(0, 255).astype(np.uint8))
                axes[c].set_title(LAB[pol], fontsize=7, pad=2)
            else:
                axes[c].imshow(np.asarray(Image.open(A / f"img{row}_{pol}.png").convert("RGB")))
                axes[c].set_xlabel(f"{float(a[f'{row}|{pol}|dino']):.3f}", fontsize=7, labelpad=1.5)
            axes[c].set_xticks([])
            axes[c].set_yticks([])
            for sp in axes[c].spines.values():
                sp.set_linewidth(0.4)
        if tag == "a":
            fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02, wspace=0.04)
        else:
            fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.16, wspace=0.04)
        fig.savefig(out / f"visual_{tag}.png", dpi=600)
        plt.close(fig)
    return data_fig8(row)


DATA = {"fig3": data_fig3, "fig4": data_fig4, "fig5": data_fig5, "fig6": data_fig6, "fig7": data_fig7, "fig8": data_fig8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figs", nargs="*", default=list(DATA))
    ap.add_argument("--data", default=None, help="write the plotted numbers of the figures to this JSON, no drawing")
    a = ap.parse_args()
    if a.data:
        json.dump({k: DATA[k]() for k in a.figs}, open(a.data, "w"), indent=1, default=float)
        print("figure data written to", a.data)
        return
    for k in a.figs:
        globals()[k]()
        print(k, "saved")


if __name__ == "__main__":
    main()
