from dinoteacher.engine.city2bdd_contract import (
    TrainingStage,
    load_strict_profile,
    training_stage,
)


def test_table_s7_values_are_read_from_the_strict_config():
    profile = load_strict_profile()

    assert profile["INPUT.MIN_SIZE_TRAIN"] == (600,)
    assert profile["MODEL.BACKBONE.NAME"] == "build_vgg_backbone"
    assert profile["MODEL.ROI_HEADS.NUM_CLASSES"] == 8
    assert profile["SOLVER.MAX_ITER"] == 100000
    assert profile["SEMISUPNET.BURN_UP_STEP"] == 20000
    assert profile["SEMISUPNET.ETJC_START_ITER"] == 25000
    assert profile["SEMISUPNET.ETJC_LOSS_WEIGHT_ES"] == 0.1
    assert not any("COLLAB_" in key for key in profile)


def test_training_stage_boundaries():
    assert training_stage(19999, 20000, 25000) is TrainingStage.BURN_IN
    assert training_stage(20000, 20000, 25000) is TrainingStage.MUTUAL_LEARNING
    assert training_stage(24999, 20000, 25000) is TrainingStage.MUTUAL_LEARNING
    assert training_stage(25000, 20000, 25000) is TrainingStage.PROTOTYPE_ALIGNMENT
