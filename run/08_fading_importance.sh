#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Frequency-selective fading (Table III, Fig. 6(b)) and the importance measures of Section V-C (sim_fading.py).
source "$(dirname "$0")/env.sh"
S2="--prep second --tables $OUT/costs/tables_inv2_second.npz --bler $OUT/link/bler_points.json"
for b in 0.1 0.03; do
  $PY -m tokyield.sim_fading $S2 --cfg f3_bf$b --chan bf_$b --pols T0 IL0 SAC-idx0 RND POS IL-RND IL-PI0 CH IL-CH \
      CA IL-CA ORC SAC-idx SAC-idx-csi SAC-idx-u SAC-idx-csi-u --out "$OUT/fading/e3f_bf$b.npz"
done
$PY -m tokyield.importance --prep second --tables "$OUT/costs/tables_inv2_second.npz" --out "$OUT/costs/importance_costs.npz"
for a in 0.1 0.01; do
  $PY -m tokyield.sim_fading $S2 --cfg e6_awgn_$a --chan awgn_$a --extra "$OUT/costs/importance_costs.npz" \
      --pols T0 IL0 SAC-idx0 RND POS IL-RND IL-PI0 CA IMP-occ IMP-ig IMP-att SAC-idx SAC-idx-kocc0 SAC-idx-kocc \
      SAC-idx-kig0 SAC-idx-kig SAC-idx-katt0 SAC-idx-katt --out "$OUT/fading/e6sim.npz"
done
