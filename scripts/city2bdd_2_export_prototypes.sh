#!/usr/bin/env bash
# Step 2/4: export frozen expert prototypes from the 20k checkpoint.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

EXPERT_OUTPUT_DIR="${EXPERT_OUTPUT_DIR:-output/ets_expert/city2bdd7}"
NUM_GPUS="${NUM_GPUS:-4}"
CONFIG="${CONFIG:-configs/vit_labeller_city2bdd.yaml}"
NUM_CLASSES="${NUM_CLASSES:-7}"
CHECKPOINT_ITERATION="${CHECKPOINT_ITERATION:-20000}"
CHECKPOINT="${CHECKPOINT:-${EXPERT_OUTPUT_DIR}/model_0019999.pth}"
DATASET="${DATASET:-BDD_day_train_city2bdd}"
OUTPUT="${OUTPUT:-${EXPERT_OUTPUT_DIR}/prototypes/BDD_day_train_city2bdd_iter${CHECKPOINT_ITERATION}.pt}"

python export_city2bdd_prototypes.py \
  --num-gpus "${NUM_GPUS}" \
  --config-file "${CONFIG}" \
  --checkpoint "${CHECKPOINT}" \
  --checkpoint-iteration "${CHECKPOINT_ITERATION}" \
  --dataset "${DATASET}" \
  --output "${OUTPUT}" \
  MODEL.ROI_HEADS.NUM_CLASSES "${NUM_CLASSES}"
