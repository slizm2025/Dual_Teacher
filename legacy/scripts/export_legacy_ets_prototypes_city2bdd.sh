#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT="${CHECKPOINT:?set the legacy 20k expert checkpoint path}"
OUTPUT="${OUTPUT:?set the expert prototype artifact output path}"
PROTOTYPE_HEAD_SEED="${PROTOTYPE_HEAD_SEED:-2026}"

python export_legacy_ets_expert_prototypes.py \
  --num-gpus 4 \
  --config-file configs/vit_labeller_ets_expert.yaml \
  --checkpoint "${CHECKPOINT}" \
  --checkpoint-iteration 20000 \
  --prototype-head-seed "${PROTOTYPE_HEAD_SEED}" \
  --dataset BDD_day_train \
  --output "${OUTPUT}"
