#!/usr/bin/env bash
set -euo pipefail

# City->BDD 三阶段协同伪标签融合训练（严格 ETS 基线版）。
# 融合(COLLAB_*)是唯一有意偏离论文之处，其余非融合设置全部对齐 Table S7 / Algorithm 1：
#   阶段1: 双方同时检测且类别一致 -> score^alpha * quality^beta 质量感知加权融合
#   阶段2: 双方同时检测但类别不一致 -> 融合类别分布，软标签训练
#   阶段3: 仅单边检测到 -> 按置信度阈值过滤（专家侧 BBOX_THRESHOLD=0.8，
#          teacher 侧 COLLAB_TEACHER_UNILATERAL_THRESHOLD=0.8；论文为 1.0=禁用）
#
# 严格基线由两部分保证：
#   - 入口 run_ets_city2bdd.py -> ETSCityToBDDTrainer：burn-in 期间 teacher 冻结，
#     20k 硬拷贝 student->teacher，此后每步在 student 更新后 EMA(0.9996)；
#     专家原型必须为离线导出的 20k artifact；原型库随 checkpoint 保存（resume 安全）。
#   - configs/ets_city2bdd_strict.yaml：600px / 100k 迭代 / burn-in 20k / 对齐起始 25k /
#     lambda_ES=0.1；非融合键由 city2bdd_contract 校验，改数值只能改该 yaml。
#
# 前置步骤（服务器上按序执行，均为必须）：
#   1) scripts/train_ets_expert_city2bdd.sh      # 专家重训 40k（ckpt 内含 prototype_head）
#   2) scripts/export_ets_prototypes_city2bdd.sh # 20k ckpt -> 专家原型 artifact
#   3) scripts/gen_bdd_labels_ets_expert.sh      # 40k ckpt -> BDD 伪标签 pkl
# 注意：旧 pkl（/home/storage/zsl/output/dino_label/vith16plus/...，出自 60k 训练的
# 45k checkpoint）不符合论文 40k 专家设置，勿再用于严格基线。

EXPERT_OUTPUT_DIR="${EXPERT_OUTPUT_DIR:-output/ets_expert/cityscapes_dinov3_hplus}"
EXPERT_PSEUDOGT="${EXPERT_PSEUDOGT:-${EXPERT_OUTPUT_DIR}/gen_labels_bdd/predictions/BDD_day_train_dino_anno_vith16plus.pkl}"
EXPERT_PROTOTYPES="${EXPERT_PROTOTYPES:-${EXPERT_OUTPUT_DIR}/prototypes/BDD_day_train_iter20000.pt}"

OUTPUT_DIR="${OUTPUT_DIR:-/home/storage/zsl/output/dual_teacher/city2bdd_collab3stage_strict}"
LOG_DIR="${OUTPUT_DIR}/logs"
LOG_FILE="${LOG_DIR}/train_city2bdd_collab3stage_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${OUTPUT_DIR}/train.pid"

if [[ ! -f "${EXPERT_PSEUDOGT}" ]]; then
  echo "ERROR: expert pseudo labels not found: ${EXPERT_PSEUDOGT}" >&2
  echo "Run scripts/gen_bdd_labels_ets_expert.sh (uses the 40k expert checkpoint) first," >&2
  echo "or point EXPERT_PSEUDOGT at an existing strict-expert pkl." >&2
  exit 1
fi
if [[ ! -f "${EXPERT_PROTOTYPES}" ]]; then
  echo "ERROR: expert prototypes not found: ${EXPERT_PROTOTYPES}" >&2
  echo "Run scripts/export_ets_prototypes_city2bdd.sh (uses the 20k expert checkpoint) first," >&2
  echo "or point EXPERT_PROTOTYPES at an existing artifact." >&2
  exit 1
fi

# VGG16 backbone 初始化权重（MODEL.WEIGHTS）：优先用本仓库的，
# 不存在则回退到 DINO_Teacher-main 里的那份
VGG_WEIGHTS="weights/vgg16_bn-6c64b313_converted.pth"
if [[ ! -f "${VGG_WEIGHTS}" ]]; then
  VGG_WEIGHTS="${HOME}/DINO_Teacher-main/weights/vgg16_bn-6c64b313_converted.pth"
fi
if [[ ! -f "${VGG_WEIGHTS}" ]]; then
  echo "ERROR: VGG16 backbone weights not found in either:" >&2
  echo "  weights/vgg16_bn-6c64b313_converted.pth (repo root)" >&2
  echo "  ${VGG_WEIGHTS}" >&2
  echo "Locate it with: find ~/DINO_Teacher-main -name 'vgg16_bn*'" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

# 命令行只传融合(COLLAB_*)与路径类参数；非融合数值一律以 strict yaml 为唯一来源，
# 由 validate_strict_cfg 把关（COLLAB_* 键被契约明确排除）。
nohup python run_ets_city2bdd.py \
  --resume \
  --num-gpus 4 \
  --config-file configs/ets_city2bdd_strict.yaml \
  OUTPUT_DIR "${OUTPUT_DIR}" \
  MODEL.WEIGHTS "${VGG_WEIGHTS}" \
  SEMISUPNET.LABELER_TARGET_PSEUDOGT "${EXPERT_PSEUDOGT}" \
  SEMISUPNET.ETJC_EXPERT_PROTOTYPES "${EXPERT_PROTOTYPES}" \
  SEMISUPNET.USE_COLLABORATIVE_LABELS True \
  SEMISUPNET.COLLAB_MATCH_IOU 0.5 \
  SEMISUPNET.COLLAB_JITTER_QUALITY True \
  SEMISUPNET.COLLAB_JITTER_NUM 5 \
  SEMISUPNET.COLLAB_JITTER_TOPK 30 \
  SEMISUPNET.COLLAB_FUSION_ALPHA 1.0 \
  SEMISUPNET.COLLAB_FUSION_BETA 1.0 \
  SEMISUPNET.COLLAB_MATCHED_SCORE_THRESHOLD 0.5 \
  SEMISUPNET.COLLAB_SOFT_INCONSISTENT True \
  SEMISUPNET.COLLAB_CLASS_MODE soft \
  SEMISUPNET.COLLAB_TEACHER_UNILATERAL_THRESHOLD 0.8 \
  > "${LOG_FILE}" 2>&1 &

echo "$!" > "${PID_FILE}"

echo "City->BDD strict collaborative 3-stage training started in background."
echo "PID: $(cat "${PID_FILE}")"
echo "Log: ${LOG_FILE}"
echo "Config: configs/ets_city2bdd_strict.yaml (600px, 100k iters, lambda_ES=0.1)"
echo "Trainer: ETSCityToBDDTrainer (burn-in copy @20k, post-step EMA, offline expert prototypes)"
echo "Expert pseudo labels: ${EXPERT_PSEUDOGT}"
echo "Expert prototypes: ${EXPERT_PROTOTYPES}"
echo "VGG16 init weights: ${VGG_WEIGHTS}"
echo "Watch logs with:"
echo "  tail -f ${LOG_FILE}"
