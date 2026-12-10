#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Numbers and figures of the paper from the stored results in paper_results/ (CPU, about a minute).
#   run/paper.sh             numbers from paper_results/derived/, figures to figures/
#   run/paper.sh --recompute rebuilds paper_results/derived/ from the stored simulation outputs first
source "$(dirname "$0")/env.sh"
$PY paper_tools/paper_numbers.py "$@" --json paper_numbers.json
FIGDIR=${FIGDIR:-figures} $PY paper_tools/figures.py
