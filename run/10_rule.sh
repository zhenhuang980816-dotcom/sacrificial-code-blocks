#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Rule (17) against rule (16) in the draws of Table I (Sections IV-A and V-B).
source "$(dirname "$0")/env.sh"
R="--bler $OUT/link/bler_punctured.json --choice $OUT/calibration/depth_choice.json"
$PY -m tokyield.sim_rule $R --prep second --tables "$OUT/costs/tables_inv2_second.npz" --out "$OUT/rule/e2_inv2.npz"
$PY -m tokyield.sim_rule $R --prep coco --tables "$OUT/costs/tables_coco.npz" --out "$OUT/rule/e2_coco.npz"
