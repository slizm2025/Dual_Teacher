#!/usr/bin/env bash
set -euo pipefail

EXPERT_PSEUDOGT="${EXPERT_PSEUDOGT:?set the 40k expert pseudo-label pickle path}"
EXPERT_PROTOTYPES="${EXPERT_PROTOTYPES:?set the 20k expert prototype artifact path}"
OUTPUT_DIR="${OUTPUT_DIR:-output/ets/city2bdd_strict}"

python run_ets_city2bdd.py \
  --resume \
  --num-gpus 4 \
  --config-file configs/ets_city2bdd_strict.yaml \
  OUTPUT_DIR "${OUTPUT_DIR}" \
  SEMISUPNET.LABELER_TARGET_PSEUDOGT "${EXPERT_PSEUDOGT}" \
  SEMISUPNET.ETJC_EXPERT_PROTOTYPES "${EXPERT_PROTOTYPES}"
