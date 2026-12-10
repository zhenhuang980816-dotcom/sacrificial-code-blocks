#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Long-codeword baseline LC of Table I: block error rates against the erased fraction and damages of lost codewords.
source "$(dirname "$0")/env.sh"
$PY -m tokyield.long_codeword bler --ref_bler "$OUT/link/bler_points.json" --pilot --out "$OUT/lc/lc_bler_pilot.json"
$PY -m tokyield.long_codeword bler --ref_bler "$OUT/link/bler_points.json" --refine "$OUT/lc/lc_bler_pilot.json" \
    --out "$OUT/lc/lc_bler.json"
$PY -m tokyield.long_codeword fail --out "$OUT/lc/lc_fail.npz"
