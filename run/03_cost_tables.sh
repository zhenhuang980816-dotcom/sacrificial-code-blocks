#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Repair costs (6) and BS-side costs (7) of every tile and interleaved block (one GPU, the longest step).
source "$(dirname "$0")/env.sh"
C=$OUT/costs
$PY -m tokyield.cost_tables --prep first --idx $(seq 0 2 998) --out "$C/first_images/first_even.npz"
$PY -m tokyield.cost_tables --prep first --idx $(seq 1 2 999) --no_k --out "$C/first_images/first_odd.npz"
$PY -m tokyield.cost_tables --prep second --n 400 --nn --out "$C/tables_inv2_second.npz"
$PY -m tokyield.cost_tables --prep coco --n 400 --out "$C/tables_coco.npz"
$PY -m tokyield.cost_tables --prep third --n 400 --nn --no_k --out "$C/tables_inv2_third.npz"
