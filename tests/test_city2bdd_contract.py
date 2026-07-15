from types import SimpleNamespace

import pytest

from dinoteacher.data.city2bdd_schema import (
    CITY2BDD_CLASS_NAMES,
    remap_city2bdd_annotations,
    validate_city2bdd_class_ids,
)
from dinoteacher.engine.city2bdd_contract import (
    BASELINE_CORE_VALUES,
    COLLAB3STAGE_FUSION_VALUES,
    ETJC_VALUES,
    EIGHT_CLASS_PROFILE,
    IMPLEMENTATION_VALUES,
    PAPER_FUSION_VALUES,
    SEVEN_CLASS_PROFILE,
    TrainingStage,
    build_contract_report,
    contract_snapshot,
    detect_class_profile,
    is_paper_etct,
    target_loss_weight,
    training_stage,
    validate_cli_syntax,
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


def _cfg(fusion_values, etjc_enable=True, profile=SEVEN_CLASS_PROFILE, strict_provenance=True):
    values = {
        "OUTPUT_DIR": "out",
        "MODEL.WEIGHTS": "w.pth",
        "SEMISUPNET.LABELER_TARGET_PSEUDOGT": "p.pkl",
        "SEMISUPNET.ETJC_EXPERT_PROTOTYPES": "",
        "SEMISUPNET.STRICT_PROVENANCE": strict_provenance,
    }
    values.update(profile)
    values.update(BASELINE_CORE_VALUES)
    values.update(IMPLEMENTATION_VALUES)
    values.update(ETJC_VALUES)
    values.update(fusion_values)
    values["SEMISUPNET.ETJC_ENABLE"] = etjc_enable
    return _namespace(values)


# ---- schema ----

def test_city2bdd_schema_filters_train_and_compacts_sparse_ids():
    records = [
        {
            "annotations": [
                {"category_id": class_id, "bbox": [0, 0, 1, 1]} for class_id in range(8)
            ]
        }
    ]
    remapped = remap_city2bdd_annotations(records)

    assert [item["category_id"] for item in remapped[0]["annotations"]] == list(range(7))
    assert validate_city2bdd_class_ids(remapped) == set(range(7))
    assert len(CITY2BDD_CLASS_NAMES) == 7


# ---- reference values ----

def test_table_s7_reference_values():
    assert BASELINE_CORE_VALUES["SOLVER.BASE_LR"] == 0.04
    assert BASELINE_CORE_VALUES["SEMISUPNET.EMA_KEEP_RATE"] == 0.9996
    assert SEVEN_CLASS_PROFILE["MODEL.ROI_HEADS.NUM_CLASSES"] == 7
    assert EIGHT_CLASS_PROFILE["MODEL.ROI_HEADS.NUM_CLASSES"] == 8
    assert ETJC_VALUES["SEMISUPNET.ETJC_LOSS_WEIGHT_ES"] == 0.1
    assert PAPER_FUSION_VALUES["SEMISUPNET.COLLAB_TEACHER_UNILATERAL_THRESHOLD"] == 1.0


# ---- mode is DIAGNOSED, never enforced ----

def test_standard_modes_are_labelled():
    assert build_contract_report(_cfg(PAPER_FUSION_VALUES)).mode == "paper_baseline"
    assert build_contract_report(_cfg(COLLAB3STAGE_FUSION_VALUES)).mode == "collab3stage"
    assert (
        build_contract_report(_cfg(COLLAB3STAGE_FUSION_VALUES, etjc_enable=False)).mode
        == "fusion_only_ablation"
    )


def test_baseline_drift_is_reported_not_rejected():
    cfg = _cfg(COLLAB3STAGE_FUSION_VALUES)
    cfg.SOLVER.BASE_LR = 0.01
    report = build_contract_report(cfg)
    assert report.mode == "custom_experiment"
    assert report.nearest_template == "collab3stage"
    assert any(key == "SOLVER.BASE_LR" for key, _, _ in report.diffs)


def test_hybrid_fusion_is_reported_not_rejected():
    hybrid = dict(COLLAB3STAGE_FUSION_VALUES)
    hybrid["SEMISUPNET.COLLAB_MATCHED_SCORE_THRESHOLD"] = 0.3
    report = build_contract_report(_cfg(hybrid))
    assert report.mode == "custom_experiment"
    assert any(key.endswith("COLLAB_MATCHED_SCORE_THRESHOLD") for key, _, _ in report.diffs)


def test_ablation_names_nearest_template():
    cfg = _cfg(COLLAB3STAGE_FUSION_VALUES)
    cfg.SEMISUPNET.ETJC_LOSS_WEIGHT_ES = 0.05  # ablation on lambda_ES
    report = build_contract_report(cfg)
    assert report.mode == "custom_experiment"
    assert report.nearest_template == "collab3stage"
    assert any(key.endswith("ETJC_LOSS_WEIGHT_ES") for key, _, _ in report.diffs)


def test_is_paper_etct_distinguishes_fusion():
    assert is_paper_etct(_cfg(PAPER_FUSION_VALUES))
    assert not is_paper_etct(_cfg(COLLAB3STAGE_FUSION_VALUES))


# ---- class profiles (seven / eight / custom) ----

def test_class_profiles_detected():
    assert detect_class_profile(_cfg(COLLAB3STAGE_FUSION_VALUES, profile=SEVEN_CLASS_PROFILE)) == "seven"
    assert detect_class_profile(_cfg(COLLAB3STAGE_FUSION_VALUES, profile=EIGHT_CLASS_PROFILE)) == "eight"


def test_unknown_num_classes_is_custom_not_rejected():
    cfg = _cfg(COLLAB3STAGE_FUSION_VALUES)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 10
    assert detect_class_profile(cfg) == "custom"
    report = build_contract_report(cfg)  # must not raise
    assert report.class_profile == "custom"


def test_num_classes_dataset_mismatch_is_reported():
    bad = dict(EIGHT_CLASS_PROFILE)
    bad["DATASETS.TRAIN_UNLABEL"] = SEVEN_CLASS_PROFILE["DATASETS.TRAIN_UNLABEL"]
    report = build_contract_report(_cfg(COLLAB3STAGE_FUSION_VALUES, profile=bad))
    assert report.class_profile == "eight"
    assert any(key == "DATASETS.TRAIN_UNLABEL" for key, _, _ in report.diffs)


# ---- snapshot ----

def test_snapshot_reports_diff_and_does_not_crash_on_custom():
    cfg = _cfg(COLLAB3STAGE_FUSION_VALUES)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 10  # custom profile
    cfg.SOLVER.BASE_LR = 0.02
    report = build_contract_report(cfg)
    text, has_diffs = contract_snapshot(cfg, report)
    assert has_diffs
    assert "*DIFF" in text
    assert "custom" in text


def test_snapshot_clean_run_has_no_diffs():
    cfg = _cfg(COLLAB3STAGE_FUSION_VALUES)
    report = build_contract_report(cfg)
    _, has_diffs = contract_snapshot(cfg, report)
    assert not has_diffs


# ---- CLI: syntax only, no whitelist ----

def test_cli_syntax_allows_any_key_pairs():
    validate_cli_syntax(["OUTPUT_DIR", "x", "SEMISUPNET.EMA_KEEP_RATE", "0.99"])
    validate_cli_syntax([])
    with pytest.raises(ValueError, match="KEY VALUE pairs"):
        validate_cli_syntax(["SOLVER.BASE_LR"])


# ---- stages and loss weights ----

def test_training_stage_boundaries():
    assert training_stage(19999) is TrainingStage.BURN_IN
    assert training_stage(20000) is TrainingStage.MUTUAL_LEARNING
    assert training_stage(24999) is TrainingStage.MUTUAL_LEARNING
    assert training_stage(25000) is TrainingStage.PROTOTYPE_ALIGNMENT


def test_target_regression_losses_are_not_zeroed():
    cfg = _cfg(COLLAB3STAGE_FUSION_VALUES)
    assert target_loss_weight("loss_box_reg_pseudo", cfg) == 1.0
    assert target_loss_weight("loss_rpn_loc_pseudo", cfg) == 1.0
    assert target_loss_weight("loss_cls", cfg) == 1.0
