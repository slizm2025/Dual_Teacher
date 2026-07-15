#!/usr/bin/env bash
# Step 1/4: train the frozen DINOv3 ViT-H+ expert (7 classes, 592px, 40k).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUTPUT_DIR="${OUTPUT_DIR:-output/ets_expert/city2bdd7}"
NUM_GPUS="${NUM_GPUS:-4}"
CONFIG="${CONFIG:-configs/vit_labeller_city2bdd.yaml}"
NUM_CLASSES="${NUM_CLASSES:-7}"

python run_city2bdd_expert.py \
  --num-gpus "${NUM_GPUS}" \
  --config-file "${CONFIG}" \
  OUTPUT_DIR "${OUTPUT_DIR}" \
  MODEL.ROI_HEADS.NUM_CLASSES "${NUM_CLASSES}"
