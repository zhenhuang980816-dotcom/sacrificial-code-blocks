#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Link-level runs (sim_link.py): row IMP of Table I, Fig. 6(a), Fig. 7, Table III (N = 48), upper part of Table IV.
source "$(dirname "$0")/env.sh"
S2="--prep second --tables $OUT/costs/tables_inv2_second.npz --bler $OUT/link/bler_points.json"
CO="--prep coco --tables $OUT/costs/tables_coco.npz --bler $OUT/link/bler_points.json"
L=$OUT/link
for a in 0.1 0.01; do c=$([ $a = 0.1 ] && echo "" || echo 1)
  $PY -m tokyield.sim_link $S2 --cfg e1_imp$c --seed 20261107 --chan awgn_$a --pols T0 RND IMP --out "$OUT/table1/imp_inv2.npz"
  $PY -m tokyield.sim_link $CO --cfg e1_impc$c --seed 20261107 --chan awgn_$a --pols T0 RND IMP --out "$OUT/table1/imp_coco.npz"
done
for a in 0.003 0.01 0.03 0.1 0.3; do
  $PY -m tokyield.sim_link $S2 --cfg e2_a$a --chan awgn_$a --draws 1 \
      --pols T0 IL0 RND POS IL-RND IL-PI0 CA IL-CA ORC SAC-idx0 SAC-idx --out "$L/e2.npz"
done
P4="T0 IL0 RND POS IL-RND IL-PI0 CA SAC-idx0 SAC-idx"
$PY -m tokyield.sim_link $S2 --cfg e4_u2 --users 2 --draws 1 --pols $P4 --out "$L/e4.npz"
$PY -m tokyield.sim_link $S2 --cfg e4_u8 --users 8 --draws 1 --pols $P4 --out "$L/e4.npz"
$PY -m tokyield.sim_link $S2 --cfg e4_w1 --w 1 --draws 1 --pols $P4 --out "$L/e4.npz"
$PY -m tokyield.sim_link $S2 --cfg e4_w4 --w 4 --draws 1 --pols $P4 --out "$L/e4.npz"
$PY -m tokyield.sim_link $S2 --cfg e5_het --rx_list mg mg nn nn \
    --pols T0 IL0 RND POS IL-RND CA SAC-idx0 SAC-idx --out "$L/e5.npz"
$PY -m tokyield.sim_link $S2 --cfg e6 --draws 1 --pols T0 IL0 RND IL-RND SAC0 SAC SAC-idx0 SAC-idx \
    SAC-s1-idx0 SAC-s1-idx SAC-s2-idx0 SAC-s2-idx SAC-s4-idx0 SAC-s4-idx SAC-sep-idx0 SAC-sep-idx \
    SAC-noil-idx0 SAC-noil-idx SAC-orc-idx0 SAC-orc-idx SAC-idx-rord0 SAC-idx-rord --out "$L/e6.npz"
