#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Center crop and VQ-16 tokens of the four image sets (one GPU, about 10 minutes).
source "$(dirname "$0")/env.sh"
$PY -m tokyield.prepare --data "$DATA" --weights "$TOKYIELD_WEIGHTS" --lists paper_results/images \
    --sets first second third coco --out "$TOKYIELD_WORK"
