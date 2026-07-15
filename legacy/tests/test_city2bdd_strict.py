from types import SimpleNamespace

import torch

from dinoteacher.data.city2bdd_schema import (
    CITY2BDD_CLASS_NAMES,
    remap_city2bdd_annotations,
    validate_city2bdd_class_ids,
)
from dinoteacher.engine.city2bdd_strict_contract import (
    BASELINE_VALUES,
    TrainingStage,
    target_loss_weight,
    training_stage,
    validate_city2bdd_baseline,
)


def _namespace(mapping):
    root = {}
    for dotted_key, value in mapping.items():
        node = root
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def convert(value):
        if isinstance(value, dict):
            return SimpleNamespace(**{key: convert(item) for key, item in value.items()})
        return value

    return convert(root)


def test_city2bdd_schema_filters_train_and_compacts_sparse_ids():
    records = [
        {
            "annotations": [
                {"category_id": class_id, "bbox": [0, 0, 1, 1]}
                for class_id in range(8)
            ]
        }
    ]
    remapped = remap_city2bdd_annotations(records)

    assert [item["category_id"] for item in remapped[0]["annotations"]] == list(range(7))
    assert [item["category_id"] for item in records[0]["annotations"]] == list(range(8))
    assert validate_city2bdd_class_ids(remapped) == set(range(7))
    assert len(CITY2BDD_CLASS_NAMES) == 7


def test_stage_boundaries_keep_etct_active_when_etjc_starts():
    assert training_stage(19999) is TrainingStage.BURN_IN
    assert training_stage(20000) is TrainingStage.MUTUAL_LEARNING
    assert training_stage(24999) is TrainingStage.MUTUAL_LEARNING
    assert training_stage(25000) is TrainingStage.PROTOTYPE_ALIGNMENT


def test_table_s7_contract_and_target_regression_weights():
    values = dict(BASELINE_VALUES)
    values["SEMISUPNET.USE_COLLABORATIVE_LABELS"] = True
    cfg = _namespace(values)
    validate_city2bdd_baseline(cfg)

    assert target_loss_weight("loss_cls_pseudo", cfg) == 1.0
    assert target_loss_weight("loss_rpn_loc_pseudo", cfg) == 1.0
    assert target_loss_weight("loss_box_reg_pseudo", cfg) == 1.0


def test_pseudo_regression_loss_is_not_zeroed():
    values = dict(BASELINE_VALUES)
    values["SEMISUPNET.USE_COLLABORATIVE_LABELS"] = True
    cfg = _namespace(values)
    regression = torch.tensor(2.5)

    assert regression * target_loss_weight("loss_box_reg_pseudo", cfg) == regression
