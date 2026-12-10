#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Block error rates of the code blocks on AWGN, the operating points, and the punctured block error rate (one GPU).
source "$(dirname "$0")/env.sh"
$PY -m tokyield.bler points --out "$OUT/link/bler_points.json"
$PY -m tokyield.bler punctured --ref_bler "$OUT/link/bler_points.json" --out "$OUT/link/bler_punctured.json"
