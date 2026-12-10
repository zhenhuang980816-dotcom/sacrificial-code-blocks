#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Table V times, the visual example of Fig. 8, and the occlusion-importance check of Sections I and V-B.
source "$(dirname "$0")/env.sh"
$PY -m tokyield.timing --prep second --out "$OUT/timing/timing.json"
$PY -m tokyield.visual --prep second --tables "$OUT/costs/tables_inv2_second.npz" \
    --choice "$OUT/calibration/depth_choice.json" --bler "$OUT/link/bler_punctured.json" \
    --rows 51 --rho 0.16 --op awgn_0.1 --out "$OUT/visual"
$PY -m tokyield.importance_check --ref "$OUT/costs/first_images" --out "$OUT/validation/importance_check.json"
