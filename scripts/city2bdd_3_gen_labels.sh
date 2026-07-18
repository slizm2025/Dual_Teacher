#!/usr/bin/env bash
# Step 3/4: generate BDD pseudo labels from the 40k expert checkpoint,
# filter at 0.8, and sign the artifact with a provenance sidecar.
#
# Multi-GPU note: ranks finish inference at different times. run_city2bdd_expert.py
# raises the process-group timeout to 6h so faster ranks can wait for slower ones
# without the default 30-minute NCCL watchdog killing the job.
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

# Make NCCL waits explicit; the actual process-group deadline is set in Python.
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"

if [[ -f "${GEN_OUTPUT_DIR}/last_checkpoint" ]]; then
  echo "ERROR: ${GEN_OUTPUT_DIR}/last_checkpoint would override MODEL.WEIGHTS" >&2
  exit 1
fi

# Drop incomplete multi-GPU shards from a previous interrupted gen-labels run.
if [[ -d "${GEN_OUTPUT_DIR}/predictions/_shards" ]]; then
  echo "Removing leftover shard dir: ${GEN_OUTPUT_DIR}/predictions/_shards"
  rm -rf "${GEN_OUTPUT_DIR}/predictions/_shards"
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
