#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Table I, Figs. 3 to 5 and the lower part of Table IV (one GPU per data set).
source "$(dirname "$0")/env.sh"
B=$OUT/link/bler_punctured.json
CH=$OUT/calibration/depth_choice.json
ALL="T0 IL0 RND PRP SPR POS IL-RND IL-PRP PI0 PI1 IL-PI0 IL-PI1 CA IL-CA ORC SACN"
$PY -m tokyield.sim_main eval --prep second --bler "$B" --tables "$OUT/costs/tables_inv2_second.npz" --choice "$CH" \
    --pols $ALL --out "$OUT/table1/inv2.npz"
$PY -m tokyield.sim_main eval --prep coco --bler "$B" --tables "$OUT/costs/tables_coco.npz" --choice "$CH" \
    --pols $ALL --out "$OUT/table1/coco.npz"
# cost sources of TokYield on the third images (p0 = 10 %)
$PY -m tokyield.sim_main eval --prep third --bler "$B" --tables "$OUT/costs/tables_inv2_third.npz" --choice "$CH" \
    --est "$OUT/costs/estimator_third.npz" --ops awgn_0.1 \
    --pols T0 IL0 RND POS IL-RND IL-PI0 SACN SACN-E SACN-POS SACN-CN SACN-IMP --out "$OUT/table1/third.npz"
# estimated costs on COCO, added to a copy of the COCO file of Table I (same draws)
cp "$OUT/table1/coco.npz" "$OUT/table1/coco_est.npz"
$PY -m tokyield.sim_main eval --prep coco --bler "$B" --tables "$OUT/costs/tables_coco.npz" --choice "$CH" \
    --est "$OUT/costs/estimator_coco.npz" --pols SACN-E --out "$OUT/table1/coco_est.npz"
