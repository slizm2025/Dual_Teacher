#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-output/ets_expert/cityscapes_dinov3_hplus}"

python train_net.py \
  --num-gpus 4 \
  --config-file configs/vit_labeller_ets_expert.yaml \
  OUTPUT_DIR "${OUTPUT_DIR}"
