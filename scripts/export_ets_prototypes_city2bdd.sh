#!/usr/bin/env bash
set -euo pipefail

EXPERT_OUTPUT_DIR="${EXPERT_OUTPUT_DIR:-output/ets_expert/cityscapes_dinov3_hplus}"
CHECKPOINT="${CHECKPOINT:-${EXPERT_OUTPUT_DIR}/model_0019999.pth}"
OUTPUT="${OUTPUT:-${EXPERT_OUTPUT_DIR}/prototypes/BDD_day_train_iter20000.pt}"

python export_ets_expert_prototypes.py \
  --num-gpus 4 \
  --config-file configs/vit_labeller_ets_expert.yaml \
  --checkpoint "${CHECKPOINT}" \
  --checkpoint-iteration 20000 \
  --dataset BDD_day_train \
  --output "${OUTPUT}"
