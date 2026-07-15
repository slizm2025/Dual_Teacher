#!/usr/bin/env bash
set -euo pipefail

EXPERT_OUTPUT_DIR="${EXPERT_OUTPUT_DIR:-output/ets_expert/cityscapes_dinov3_hplus_city2bdd7}"
CHECKPOINT="${CHECKPOINT:-${EXPERT_OUTPUT_DIR}/model_0039999.pth}"
GEN_OUTPUT_DIR="${GEN_OUTPUT_DIR:-${EXPERT_OUTPUT_DIR}/gen_labels_bdd7}"
RAW_LABELS="${GEN_OUTPUT_DIR}/predictions/BDD_day_train_city2bdd_dino_anno_vith16plus.pkl"
FILTERED_LABELS="${GEN_OUTPUT_DIR}/predictions/BDD_day_train_city2bdd_dino_anno_vith16plus_filtered08.pkl"

if [[ -f "${GEN_OUTPUT_DIR}/last_checkpoint" ]]; then
  echo "ERROR: ${GEN_OUTPUT_DIR}/last_checkpoint would override MODEL.WEIGHTS" >&2
  exit 1
fi

python run_city2bdd_expert_release.py \
  --gen-labels \
  --num-gpus 4 \
  --config-file configs/vit_labeller_city2bdd_final.yaml \
  OUTPUT_DIR "${GEN_OUTPUT_DIR}" \
  MODEL.WEIGHTS "${CHECKPOINT}" \
  DATASETS.TEST '("BDD_day_train_city2bdd",)'

python filter_city2bdd_pseudo_labels.py \
  --input "${RAW_LABELS}" \
  --output "${FILTERED_LABELS}" \
  --threshold 0.8

python write_city2bdd_release_sidecar.py \
  --artifact "${FILTERED_LABELS}" \
  --checkpoint "${CHECKPOINT}" \
  --role expert_pseudo_labels \
  --checkpoint-iteration 40000 \
  --confidence-threshold 0.8
