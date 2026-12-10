#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Cost estimator of Section III-B: inputs of the four image sets, training on the first images, scores of the third
# ImageNetV2 images and of COCO (Table I row Gain (est. costs), Table IV, Table V).
source "$(dirname "$0")/env.sh"
F=$TOKYIELD_WORK/features
$PY -m tokyield.features --prep first --n 1000 --hidden --out "$F/first.npz"
$PY -m tokyield.features --prep second --n 400 --hidden --out "$F/second.npz"
$PY -m tokyield.features --prep third --n 400 --hidden --out "$F/third.npz"
$PY -m tokyield.features --prep coco --n 400 --hidden --out "$F/coco.npz"
for T in third coco; do
  $PY -m tokyield.cost_estimator --ref "$OUT/costs/first_images" --feats_old "$F/first.npz" --feats_val "$F/second.npz" \
      --tables_val "$OUT/costs/tables_inv2_second.npz" --feats_test "$F/$T.npz" \
      --out "$OUT/costs/estimator_$T.npz" --choice "$OUT/costs/estimator_$T.json"
done
