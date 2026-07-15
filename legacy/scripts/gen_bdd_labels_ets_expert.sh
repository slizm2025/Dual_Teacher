#!/usr/bin/env bash
set -euo pipefail

# 用严格 ETS 专家的 40k checkpoint（model_0039999.pth）为 BDD_day_train 生成伪标签。
# 生成走 EMA teacher（ensemble.modelTeacher），与原型导出所用模型一致。
#
# 必须使用全新 GEN_OUTPUT_DIR：train_net.py 固定 resume=True，目录里若已有
# last_checkpoint 会优先于 MODEL.WEIGHTS 被加载（旧 45k pkl 正是这么产生的）。

EXPERT_OUTPUT_DIR="${EXPERT_OUTPUT_DIR:-output/ets_expert/cityscapes_dinov3_hplus}"
CHECKPOINT="${CHECKPOINT:-${EXPERT_OUTPUT_DIR}/model_0039999.pth}"
GEN_OUTPUT_DIR="${GEN_OUTPUT_DIR:-${EXPERT_OUTPUT_DIR}/gen_labels_bdd}"
LOG_DIR="${GEN_OUTPUT_DIR}/logs"
LOG_FILE="${LOG_DIR}/gen_bdd_labels_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${GEN_OUTPUT_DIR}/gen.pid"

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "ERROR: expert checkpoint not found: ${CHECKPOINT}" >&2
  echo "Run scripts/train_ets_expert_city2bdd.sh to 40k iterations first." >&2
  exit 1
fi
if [[ -f "${GEN_OUTPUT_DIR}/last_checkpoint" ]]; then
  echo "ERROR: ${GEN_OUTPUT_DIR} already contains last_checkpoint;" >&2
  echo "it would override MODEL.WEIGHTS. Use a fresh GEN_OUTPUT_DIR." >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

nohup python train_net.py \
  --gen-labels \
  --num-gpus 4 \
  --config-file configs/vit_labeller_ets_expert.yaml \
  OUTPUT_DIR "${GEN_OUTPUT_DIR}" \
  MODEL.WEIGHTS "${CHECKPOINT}" \
  DATASETS.TEST '("BDD_day_train",)' \
  > "${LOG_FILE}" 2>&1 &

echo "$!" > "${PID_FILE}"

echo "BDD pseudo-label generation started in background."
echo "PID: $(cat "${PID_FILE}")"
echo "Checkpoint: ${CHECKPOINT}"
echo "Expected output: ${GEN_OUTPUT_DIR}/predictions/BDD_day_train_dino_anno_vith16plus.pkl"
echo "Log: ${LOG_FILE}"
echo "Watch logs with:"
echo "  tail -f ${LOG_FILE}"
