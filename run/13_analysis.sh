#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Loads, gains and intervals of the rerun (CPU), then its numbers and figures (written to $OUT/figures).
source "$(dirname "$0")/env.sh"
PAPER_RESULTS="$OUT" $PY paper_tools/paper_numbers.py --recompute --json "$OUT/paper_numbers.json"
PAPER_RESULTS="$OUT" FIGDIR="$OUT/figures" $PY paper_tools/figures.py
