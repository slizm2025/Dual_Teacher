#!/usr/bin/env bash
# One-shot archival of all superseded City->BDD generations into legacy/.
# Safe to re-run: each mv is guarded by an existence check.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p legacy/engine legacy/configs legacy/scripts legacy/runners legacy/tests

move() {
  local dest="$1"; shift
  for file in "$@"; do
    if [[ -e "${file}" ]]; then
      mv "${file}" "${dest}/"
      echo "archived: ${file}"
    fi
  done
}

move legacy/engine \
  dinoteacher/engine/city2bdd_strict_contract.py \
  dinoteacher/engine/city2bdd_strict_trainer.py \
  dinoteacher/engine/city2bdd_exact_trainer.py \
  dinoteacher/engine/city2bdd_paper_exact_trainer.py \
  dinoteacher/engine/city2bdd_closed_contract.py \
  dinoteacher/engine/city2bdd_closed_trainer.py \
  dinoteacher/engine/city2bdd_final_contract.py \
  dinoteacher/engine/city2bdd_final_trainer.py \
  dinoteacher/engine/city2bdd_release_contract.py \
  dinoteacher/engine/city2bdd_release_provenance.py \
  dinoteacher/engine/city2bdd_release_trainer.py \
  dinoteacher/engine/city2bdd_fusion_trainer.py \
  dinoteacher/data/datasets/city2bdd.py

move legacy/configs \
  configs/ets_city2bdd_strict.yaml \
  configs/ets_city2bdd_paper_strict.yaml \
  configs/ets_city2bdd_collab3stage_strict.yaml \
  configs/ets_city2bdd_final.yaml \
  configs/vit_labeller_ets_expert.yaml \
  configs/vit_labeller_city2bdd_strict.yaml \
  configs/vit_labeller_city2bdd_final.yaml

move legacy/runners \
  run_ets_city2bdd_strict.py \
  run_ets_city2bdd_final.py \
  run_ets_city2bdd_release.py \
  run_city2bdd_expert_strict.py \
  run_city2bdd_expert_final.py \
  run_city2bdd_expert_release.py \
  run_city2bdd_fusion_only.py \
  export_city2bdd_prototypes_closed.py \
  export_city2bdd_prototypes_release.py \
  export_city2bdd_prototypes_verified.py \
  export_city2bdd_expert_prototypes_strict.py \
  export_legacy_ets_expert_prototypes.py \
  write_city2bdd_release_sidecar.py

move legacy/scripts \
  scripts/run_city2bdd_fusion_only_strict.sh \
  scripts/train_city2bdd_fusion_only.sh \
  scripts/train_city2bdd_collab3stage.sh \
  scripts/train_city2bdd_collab3stage_strict_v2.sh \
  scripts/gen_bdd_labels_ets_expert.sh \
  scripts/export_ets_prototypes_city2bdd.sh \
  scripts/export_legacy_ets_prototypes_city2bdd.sh \
  scripts/run_ets_city2bdd.sh \
  scripts/train_ets_expert_city2bdd.sh \
  scripts/train_city2bdd_expert_strict.sh \
  scripts/export_city2bdd_prototypes_strict.sh \
  scripts/gen_city2bdd_labels_strict.sh \
  scripts/gen_city2bdd_labels_final.sh \
  scripts/export_city2bdd_prototypes_final.sh \
  scripts/train_city2bdd_expert_final.sh \
  scripts/train_city2bdd_final.sh \
  scripts/train_city2bdd_expert_release.sh \
  scripts/export_city2bdd_prototypes_release.sh \
  scripts/gen_city2bdd_labels_release.sh \
  scripts/train_city2bdd_release.sh

move legacy/tests \
  tests/test_city2bdd_strict.py \
  tests/test_city2bdd_final_source.py \
  tests/test_city2bdd_release_source.py

chmod +x scripts/city2bdd_1_train_expert.sh \
         scripts/city2bdd_2_export_prototypes.sh \
         scripts/city2bdd_3_gen_labels.sh \
         scripts/city2bdd_4_train.sh

echo "done. Canonical pipeline: scripts/city2bdd_{1,2,3,4}_*.sh"
