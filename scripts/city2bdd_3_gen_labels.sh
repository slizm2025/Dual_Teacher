#!/usr/bin/env bash
# Step 3/4: generate BDD pseudo labels from the 40k expert checkpoint,
# filter at 0.8, and sign the artifact with a provenance sidecar.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

EXPERT_OUTPUT_DIR="${EXPERT_OUTPUT_DIR:-output/ets_expert/city2bdd7}"
NUM_GPUS="${NUM_GPUS:-4}"
CONFIG="${CONFIG:-configs/vit_labeller_city2bdd.yaml}"
NUM_CLASSES="${NUM_CLASSES:-7}"
CHECKPOINT_ITERATION="${CHECKPOINT_ITERATION:-40000}"
CHECKPOINT="${CHECKPOINT:-${EXPERT_OUTPUT_DIR}/model_0039999.pth}"
GEN_DATASET="${GEN_DATASET:-BDD_day_train_city2bdd}"
THRESHOLD="${THRESHOLD:-0.8}"
GEN_OUTPUT_DIR="${GEN_OUTPUT_DIR:-${EXPERT_OUTPUT_DIR}/gen_labels_bdd7}"
RAW_LABELS="${GEN_OUTPUT_DIR}/predictions/BDD_day_train_city2bdd_dino_anno_vith16plus.pkl"
FILTERED_LABELS="${GEN_OUTPUT_DIR}/predictions/BDD_day_train_city2bdd_dino_anno_vith16plus_filtered08.pkl"

if [[ -f "${GEN_OUTPUT_DIR}/last_checkpoint" ]]; then
  echo "ERROR: ${GEN_OUTPUT_DIR}/last_checkpoint would override MODEL.WEIGHTS" >&2
  exit 1
fi

python run_city2bdd_expert.py \
  --gen-labels \
  --num-gpus "${NUM_GPUS}" \
  --config-file "${CONFIG}" \
  OUTPUT_DIR "${GEN_OUTPUT_DIR}" \
  MODEL.WEIGHTS "${CHECKPOINT}" \
  MODEL.ROI_HEADS.NUM_CLASSES "${NUM_CLASSES}" \
  DATASETS.TEST "(\"${GEN_DATASET}\",)"

python filter_city2bdd_pseudo_labels.py \
  --input "${RAW_LABELS}" \
  --output "${FILTERED_LABELS}" \
  --threshold "${THRESHOLD}" \
  --num-classes "${NUM_CLASSES}"

python write_city2bdd_sidecar.py \
  --artifact "${FILTERED_LABELS}" \
  --checkpoint "${CHECKPOINT}" \
  --role expert_pseudo_labels \
  --checkpoint-iteration "${CHECKPOINT_ITERATION}" \
  --num-classes "${NUM_CLASSES}" \
  --confidence-threshold "${THRESHOLD}"
