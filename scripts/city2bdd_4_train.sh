#!/usr/bin/env bash
# Step 4/4: 100k online training. CONFIG selects the experiment mode:
#   configs/ets_city2bdd_collab3stage.yaml (default) - three-stage fusion + full ETJC (paper 7-class)
#   configs/ets_city2bdd_baseline.yaml               - pure paper baseline (7-class)
#   configs/ets_city2bdd_fusion_only.yaml            - three-stage fusion, NO alignment (7-class)
#   configs/ets_city2bdd_fusion_only_reuse8.yaml     - fusion only, 8-class, REUSE existing pkl
#   configs/ets_city2bdd_collab3stage_reuse8.yaml    - fusion + ETJC, 8-class, REUSE
# reuse8 configs disable ETJC prototypes' and pseudo labels' sidecar checks
# (STRICT_PROVENANCE: False) so an existing 8-class labeller and BDD pseudo
# labels can be used without regeneration. Point EXPERT_PSEUDOGT at that pkl.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

CONFIG="${CONFIG:-configs/ets_city2bdd_collab3stage.yaml}"
NUM_GPUS="${NUM_GPUS:-4}"
EXPERT_OUTPUT_DIR="${EXPERT_OUTPUT_DIR:-output/ets_expert/city2bdd7}"
EXPERT_PSEUDOGT="${EXPERT_PSEUDOGT:-${EXPERT_OUTPUT_DIR}/gen_labels_bdd7/predictions/BDD_day_train_city2bdd_dino_anno_vith16plus_filtered08.pkl}"
EXPERT_PROTOTYPES="${EXPERT_PROTOTYPES:-${EXPERT_OUTPUT_DIR}/prototypes/BDD_day_train_city2bdd_iter20000.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-output/ets/city2bdd_$(basename "${CONFIG}" .yaml)}"
VGG_WEIGHTS="${VGG_WEIGHTS:-weights/vgg16_bn-6c64b313_converted.pth}"

# Read two switches straight from the resolved leaf config.
config_has() { grep -Eq "$1" "${CONFIG}"; }
ETJC_OFF=0
config_has '^[[:space:]]*ETJC_ENABLE:[[:space:]]*False' && ETJC_OFF=1
PROVENANCE_OFF=0
config_has '^[[:space:]]*STRICT_PROVENANCE:[[:space:]]*False' && PROVENANCE_OFF=1

REQUIRED=("${EXPERT_PSEUDOGT}" "${VGG_WEIGHTS}")
[[ "${PROVENANCE_OFF}" -eq 0 ]] && REQUIRED+=("${EXPERT_PSEUDOGT}.schema.json")
if [[ "${ETJC_OFF}" -eq 0 ]]; then
  REQUIRED+=("${EXPERT_PROTOTYPES}")
  [[ "${PROVENANCE_OFF}" -eq 0 ]] && REQUIRED+=("${EXPERT_PROTOTYPES}.schema.json")
fi
for file in "${REQUIRED[@]}"; do
  if [[ ! -f "${file}" ]]; then
    echo "ERROR: required artifact not found: ${file}" >&2
    exit 1
  fi
done

CLI_ARGS=(
  OUTPUT_DIR "${OUTPUT_DIR}"
  MODEL.WEIGHTS "${VGG_WEIGHTS}"
  SEMISUPNET.LABELER_TARGET_PSEUDOGT "${EXPERT_PSEUDOGT}"
)
if [[ "${ETJC_OFF}" -eq 0 ]]; then
  CLI_ARGS+=(SEMISUPNET.ETJC_EXPERT_PROTOTYPES "${EXPERT_PROTOTYPES}")
fi

LOG_DIR="${OUTPUT_DIR}/logs"
LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${OUTPUT_DIR}/train.pid"
mkdir -p "${LOG_DIR}"

nohup python run_ets_city2bdd.py \
  --resume \
  --num-gpus "${NUM_GPUS}" \
  --config-file "${CONFIG}" \
  "${CLI_ARGS[@]}" \
  > "${LOG_FILE}" 2>&1 &

echo "$!" > "${PID_FILE}"

echo "City->BDD ETS training started in background."
echo "Config:    ${CONFIG}  (ETJC $([[ ${ETJC_OFF} -eq 1 ]] && echo OFF || echo ON), provenance $([[ ${PROVENANCE_OFF} -eq 1 ]] && echo RELAXED || echo STRICT))"
echo "PID:       $(cat "${PID_FILE}")"
echo "Log:       ${LOG_FILE}"
echo "Output:    ${OUTPUT_DIR}"
echo "Watch stage boundaries at iterations 19999/20000/24999/25000:"
echo "  tail -f ${LOG_FILE} | grep -E 'stage=|contract snapshot'"
