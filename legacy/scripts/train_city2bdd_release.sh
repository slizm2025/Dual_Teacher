#!/usr/bin/env bash
set -euo pipefail

EXPERT_OUTPUT_DIR="${EXPERT_OUTPUT_DIR:-output/ets_expert/cityscapes_dinov3_hplus_city2bdd7}"
EXPERT_PSEUDOGT="${EXPERT_PSEUDOGT:-${EXPERT_OUTPUT_DIR}/gen_labels_bdd7/predictions/BDD_day_train_city2bdd_dino_anno_vith16plus_filtered08.pkl}"
EXPERT_PROTOTYPES="${EXPERT_PROTOTYPES:-${EXPERT_OUTPUT_DIR}/prototypes/BDD_day_train_city2bdd_iter20000.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-output/ets/city2bdd_collab3stage_release}"
VGG_WEIGHTS="${VGG_WEIGHTS:-weights/vgg16_bn-6c64b313_converted.pth}"

for file in \
  "${EXPERT_PSEUDOGT}" \
  "${EXPERT_PSEUDOGT}.schema.json" \
  "${EXPERT_PROTOTYPES}" \
  "${EXPERT_PROTOTYPES}.schema.json" \
  "${VGG_WEIGHTS}"; do
  if [[ ! -f "${file}" ]]; then
    echo "ERROR: required artifact not found: ${file}" >&2
    exit 1
  fi
done

python run_ets_city2bdd_release.py \
  --resume \
  --num-gpus 4 \
  --config-file configs/ets_city2bdd_final.yaml \
  OUTPUT_DIR "${OUTPUT_DIR}" \
  MODEL.WEIGHTS "${VGG_WEIGHTS}" \
  SEMISUPNET.LABELER_TARGET_PSEUDOGT "${EXPERT_PSEUDOGT}" \
  SEMISUPNET.ETJC_EXPERT_PROTOTYPES "${EXPERT_PROTOTYPES}"
