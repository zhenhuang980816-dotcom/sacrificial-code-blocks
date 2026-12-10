# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""The one place that maps the scheme names inside the result files to the names of the paper.

The simulators write keys "<setting>|<scheme>|<load>|<quantity>", e.g. "awgn_0.1|SACN|0.08|dino" (Table I) or
"e2_a0.1|SAC-idx|0.16|dino" (link-level runs). A scheme name ending in 0 at load 0 is the zero-load floor of a layout.
"""

# sim_base.py and sim_main.py: Table I, Figs. 3 to 5, lower part of Table IV (files table1/*.npz)
TABLE1 = {
    "RND": "RND", "PRP": "PRP", "SPR": "SPR", "POS": "POS", "IL-RND": "IL-RND", "IL-PRP": "IL-PRP",
    "PI0": "PI", "IL-PI0": "IL-PI", "PI1": "PI-CBG", "IL-PI1": "IL-PI-CBG",
    "CA": "CA", "IL-CA": "IL-CA", "ORC": "CA-ORC",
    "SACN": "TokYield",
    "SACN-E": "TokYield, cost estimator (Table IV)",
    "SACN-CN": "TokYield, nearest-neighbor copying costs (Table IV)",
    "SACN-IMP": "TokYield, occlusion importance (Table IV)",
    "SACN-POS": "TokYield, position prior (Table IV)",
    "T0": "floor of the spatial layout", "IL0": "floor of the interleaved layout", "SACN0": "floor of TokYield",
}

# sim_link.py: Fig. 6(a), Fig. 7, Table III (N = 48 column), upper part of Table IV, IMP row of Table I
# (files link/*.npz, table1/imp_*.npz); analysis.g4_cfgs renames SAC-idx to SAC and SAC to SACc
LINK = {
    "RND": "RND", "POS": "POS", "IL-RND": "IL-RND", "IL-PI0": "IL-PI", "CA": "CA", "IL-CA": "IL-CA", "ORC": "CA-ORC",
    "IMP": "IMP",
    "SAC-idx": "TokYield (s = 3, 48-bit bitmap)",
    "SAC": "Cost order, 108-bit indices (Table IV)",
    "SAC-s1-idx": "Depth s = 1 (Table IV)", "SAC-s2-idx": "Depth s = 2 (Table IV)", "SAC-s4-idx": "Depth s = 4 (Table IV)",
    "SAC-sep-idx": "Non-adjacent tiles (Table IV)", "SAC-noil-idx": "No interleaving (Table IV)",
    "SAC-idx-rord": "Random order of preemption (Table IV)", "SAC-orc-idx": "Repair costs (6), oracle (Table IV)",
}

# sim_fading.py: Table III (fading columns), Fig. 6(b) of the frequency-selective fading, importance measures of V-C
# (files fading/*.npz)
FADING = {
    "RND": "RND", "POS": "POS", "IL-RND": "IL-RND", "IL-PI0": "IL-PI", "CH": "CH", "IL-CH": "IL-CH",
    "CA": "CA", "IL-CA": "IL-CA", "ORC": "CA-ORC",
    "SAC-idx": "TokYield, rule (16)",
    "SAC-idx-csi": "rule (16) with the key (1 - eps) c",
    "SAC-idx-u": "rule (17) with the key c",
    "SAC-idx-csi-u": "TokYield-CSI, rule (17)",
    "IMP-occ": "IMP (occlusion importance)", "IMP-att": "puncturing by the attention rollout of DINOv2",
    "IMP-ig": "puncturing by the integrated gradients of the CLIP class score",
    "SAC-idx-kocc": "TokYield with occlusion importance as costs", "SAC-idx-katt": "TokYield with attention costs",
    "SAC-idx-kig": "TokYield with integrated-gradient costs",
}

# sim_rule.py (files rule/*.npz) and sim_size.py (files sizes/*.npz)
RULE = {"SACN": "TokYield, rule (16)", "SACU": "TokYield, rule (17)"}
SIZE = {"RND": "RND", "POS": "POS", "IL-RND": "IL-RND", "IL-PI0": "IL-PI", "CA": "CA", "SAC": "TokYield"}

# configuration names (first field of the keys of the link-level files)
CONFIGS = {
    "e1_imp": "row IMP of Table I, ImageNetV2, p0 = 10 %", "e1_imp1": "row IMP, ImageNetV2, p0 = 1 %",
    "e1_impc": "row IMP, COCO, p0 = 10 %", "e1_impc1": "row IMP, COCO, p0 = 1 %",
    "e2_a0.003": "Fig. 6(a), p0 = 0.3 %", "e2_a0.01": "Fig. 6(a), p0 = 1 %", "e2_a0.03": "Fig. 6(a), p0 = 3 %",
    "e2_a0.1": "Fig. 6(a), Fig. 7(a) (U = 4) and Table III (N = 48), p0 = 10 %", "e2_a0.3": "Fig. 6(a), p0 = 30 %",
    "e4_u2": "Fig. 7(a), U = 2", "e4_u8": "Fig. 7(a), U = 8", "e4_w1": "Fig. 7(a), W = 1", "e4_w4": "Fig. 7(a), W = 4",
    "e5_het": "Fig. 7(b), users 1 and 2 repair with Halton-MaskGIT, users 3 and 4 copy the nearest received token",
    "e6": "upper part of Table IV",
    "e7_n24": "Table III, N = 24", "e7_n96": "Table III, N = 96", "e7_t4": "Table III, T = 4", "e7_t8": "Table III, T = 8",
    "e7_t12": "Table III, T = 12",
    "f3_bf0.1": "Fig. 6(b) and Table III, frequency-selective fading, average block error rate 10 %",
    "f3_bf0.03": "Table III, frequency-selective fading, average block error rate 3 %",
    "e6_awgn_0.1": "importance measures of Section V-C, p0 = 10 %", "e6_awgn_0.01": "importance measures, p0 = 1 %",
}

# operating points and quality targets
OPS = {"awgn_0.1": "p0 = 10 %", "awgn_0.01": "p0 = 1 %", "awgn_0.003": "p0 = 0.3 %", "awgn_0.03": "p0 = 3 %",
       "awgn_0.3": "p0 = 30 %", "bf_0.1": "average block error rate 10 % (fading)",
       "bf_0.03": "average block error rate 3 % (fading)"}
TARGETS = {"D4": "D*_4 (RND at 4 %)", "D8": "D*_8 (RND at 8 %)"}
DATASETS = {"inv2": "ImageNetV2 (second images)", "coco": "COCO", "third": "ImageNetV2 (third images)"}


def paper_name(scheme, table=TABLE1):
    """Paper name of a scheme of the given mapping (the scheme itself when it has no entry)."""
    return table.get(scheme, scheme)
