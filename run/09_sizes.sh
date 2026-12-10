#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Code block lengths N = 24, 96 and slot lengths T = 4, 8, 12 of Table III (sim_size.py).
source "$(dirname "$0")/env.sh"
S=$OUT/sizes
$PY -m tokyield.sim_size tables --prep second --th 4 --tw 6 --out "$S/tables_n24.npz"
$PY -m tokyield.sim_size tables --prep second --th 2 --tw 3 --out "$S/tables_n96.npz"
G="sim --prep second --order index --bler $OUT/link/bler_points.json --out $S/e7.npz"
$PY -m tokyield.sim_size $G --tables "$S/tables_n24.npz" --th 4 --tw 6 --t 6 --w 1 --s 2 --cfg e7_n24
$PY -m tokyield.sim_size $G --tables "$S/tables_n96.npz" --th 2 --tw 3 --t 6 --w 4 --s 6 --cfg e7_n96
for ts in "4 5" "8 3" "12 2"; do set -- $ts
  $PY -m tokyield.sim_size $G --tables "$OUT/costs/tables_inv2_second.npz" --th 3 --tw 4 --t $1 --w 2 --s $2 --cfg e7_t$1
done
