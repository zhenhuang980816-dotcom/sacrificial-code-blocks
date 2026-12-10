#!/usr/bin/env bash
# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
# Settings shared by the run scripts; override any of them in the environment before calling a script.
#   PY                Python interpreter of the environment of requirements.txt
#   DATA              imagenetv2/<class>/<file> and coco/<file> (see README, "Data and weights")
#   TOKYIELD_WEIGHTS  folder of the pretrained weights
#   TOKYIELD_WORK     tokenized image sets (written by 01_prepare.sh)
#   OUT               outputs of a rerun, in the layout of paper_results/
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PY=${PY:-python}
export DATA=${DATA:-data}
export TOKYIELD_WEIGHTS=${TOKYIELD_WEIGHTS:-weights}
export TOKYIELD_WORK=${TOKYIELD_WORK:-work}
export OUT=${OUT:-runs}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
mkdir -p "$OUT"
