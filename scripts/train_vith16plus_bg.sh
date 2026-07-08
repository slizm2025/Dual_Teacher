#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="/home/storage/zsl/output/dino_label/vith16plus"
LOG_DIR="${OUTPUT_DIR}/logs"
LOG_FILE="${LOG_DIR}/train_resume_60000_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${OUTPUT_DIR}/train.pid"

mkdir -p "${LOG_DIR}"

nohup python train_net.py \
  --resume \
  --num-gpus 4 \
  --config configs/vit_labeller.yaml \
  OUTPUT_DIR "${OUTPUT_DIR}" \
  SOLVER.MAX_ITER 60000 \
  SOLVER.IMG_PER_BATCH_LABEL 8 \
  DATASETS.TEST '("cityscapes_val","cityscapes_foggy_val","BDD_day_val")' \
  > "${LOG_FILE}" 2>&1 &

echo "$!" > "${PID_FILE}"

echo "Training resumed in background."
echo "PID: $(cat "${PID_FILE}")"
echo "Log: ${LOG_FILE}"
echo "Watch logs with:"
echo "  tail -f ${LOG_FILE}"
