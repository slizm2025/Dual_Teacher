#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-output/ets_expert/cityscapes_dinov3_hplus_city2bdd7}"

python run_city2bdd_expert_release.py \
  --num-gpus 4 \
  --config-file configs/vit_labeller_city2bdd_final.yaml \
  OUTPUT_DIR "${OUTPUT_DIR}"
