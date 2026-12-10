#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Depth s of TokYield on the first ImageNetV2 images (Section V-A): reference curves, candidates, depth_choice.json.
source "$(dirname "$0")/env.sh"
$PY -m tokyield.sim_base --ref "$OUT/costs/first_images" --bler "$OUT/link/bler_punctured.json" --out "$OUT/calibration"
$PY -m tokyield.sim_main calibrate --ref "$OUT/costs/first_images" --reference "$OUT/calibration/reference.npz" \
    --bler "$OUT/link/bler_punctured.json" --out "$OUT/calibration/candidates.npz" --choice "$OUT/calibration/depth_choice.json"
