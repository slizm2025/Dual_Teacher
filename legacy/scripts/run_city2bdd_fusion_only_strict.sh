#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

EXPERT_PKL="${EXPERT_PKL:-/home/storage/zsl/output/dino_label/vith16plus/predictions/BDD_day_train_dino_anno_vith16plus.pkl}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/storage/zsl/output/dual_teacher/city2bdd_fusion_only_strict}"
VGG_WEIGHTS="${VGG_WEIGHTS:-weights/vgg16_bn-6c64b313_converted.pth}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
NUM_GPUS="${NUM_GPUS:-4}"

if [[ ! -f "${EXPERT_PKL}" ]]; then
  echo "ERROR: expert pseudo labels not found: ${EXPERT_PKL}" >&2
  exit 1
fi

if [[ ! -f "${VGG_WEIGHTS}" ]]; then
  echo "ERROR: VGG16 weights not found: ${VGG_WEIGHTS}" >&2
  exit 1
fi

if [[ -f "${OUTPUT_DIR}/last_checkpoint" ]]; then
  echo "ERROR: output contains an old checkpoint: ${OUTPUT_DIR}/last_checkpoint" >&2
  echo "Use a new OUTPUT_DIR to start from iteration 0." >&2
  exit 1
fi

LOG_DIR="${OUTPUT_DIR}/logs"
LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${OUTPUT_DIR}/train.pid"
mkdir -p "${LOG_DIR}"

nohup env CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" python run_city2bdd_fusion_only.py \
  --num-gpus "${NUM_GPUS}" \
  --config-file configs/ets_city2bdd_strict.yaml \
  OUTPUT_DIR "${OUTPUT_DIR}" \
  MODEL.WEIGHTS "${VGG_WEIGHTS}" \
  SEMISUPNET.LABELER_TARGET_PSEUDOGT "${EXPERT_PKL}" \
  SEMISUPNET.USE_COLLABORATIVE_LABELS True \
  SEMISUPNET.ETJC_ENABLE False \
  > "${LOG_FILE}" 2>&1 &

echo "$!" > "${PID_FILE}"

echo "Strict Cityscapes -> BDD100k fusion-only training started from iteration 0."
echo "PID: $(cat "${PID_FILE}")"
echo "Log: ${LOG_FILE}"
echo "Output: ${OUTPUT_DIR}"
echo "Teacher timing: frozen during burn-in, copied at 20k, EMA after optimizer step"
echo "ETJC: disabled"
echo "Watch logs with:"
echo "  tail -f ${LOG_FILE}"
