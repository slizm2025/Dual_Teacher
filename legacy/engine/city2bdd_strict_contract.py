from enum import Enum

from dinoteacher.data.city2bdd_schema import CITY2BDD_CLASS_NAMES


class TrainingStage(Enum):
    BURN_IN = "burn_in"
    MUTUAL_LEARNING = "mutual_learning"
    PROTOTYPE_ALIGNMENT = "prototype_alignment"


def training_stage(iteration, burn_in=20000, align_start=25000):
    if iteration < burn_in:
        return TrainingStage.BURN_IN
    if iteration < align_start:
        return TrainingStage.MUTUAL_LEARNING
    return TrainingStage.PROTOTYPE_ALIGNMENT


BASELINE_VALUES = {
    "INPUT.MIN_SIZE_TRAIN": (600,),
    "MODEL.BACKBONE.NAME": "build_vgg_backbone",
    "MODEL.ROI_HEADS.NUM_CLASSES": len(CITY2BDD_CLASS_NAMES),
    "SOLVER.BASE_LR": 0.04,
    "SOLVER.IMG_PER_BATCH_LABEL": 8,
    "SOLVER.IMG_PER_BATCH_UNLABEL": 8,
    "SOLVER.MAX_ITER": 100000,
    "DATASETS.TRAIN_LABEL": ("cityscapes_fine_instance_seg_train_city2bdd",),
    "DATASETS.TRAIN_UNLABEL": ("BDD_day_train_city2bdd",),
    "DATASETS.TEST": ("BDD_day_val_city2bdd",),
    "SEMISUPNET.BBOX_THRESHOLD": 0.8,
    "SEMISUPNET.BURN_UP_STEP": 20000,
    "SEMISUPNET.EMA_KEEP_RATE": 0.9996,
    "SEMISUPNET.UNSUP_LOSS_WEIGHT": 1.0,
    "SEMISUPNET.SUP_LOSS_WEIGHT": 1.0,
    "SEMISUPNET.USE_FEATURE_ALIGN": False,
    "SEMISUPNET.DIS_LOSS_WEIGHT": 0.0,
    "SEMISUPNET.ETJC_ENABLE": True,
    "SEMISUPNET.ETJC_PROTO_DIM": 128,
    "SEMISUPNET.ETJC_PROTO_MOMENTUM": 0.999,
    "SEMISUPNET.ETJC_START_ITER": 25000,
    "SEMISUPNET.ETJC_EXPERT_FREEZE_ITER": 20000,
    "SEMISUPNET.ETJC_LOSS_WEIGHT_ES": 0.1,
    "SEMISUPNET.ETJC_LOSS_WEIGHT_TS": 1.0,
    "SEMISUPNET.ETJC_LOSS_WEIGHT_CD": 1.0,
}

FUSION_KEYS = frozenset(
    {
        "SEMISUPNET.COLLAB_MATCH_IOU",
        "SEMISUPNET.COLLAB_TEACHER_UNILATERAL_THRESHOLD",
        "SEMISUPNET.COLLAB_FUSION_ALPHA",
        "SEMISUPNET.COLLAB_FUSION_BETA",
        "SEMISUPNET.COLLAB_SOFT_INCONSISTENT",
        "SEMISUPNET.COLLAB_CLASS_MODE",
        "SEMISUPNET.COLLAB_CLASS_DISCREPANCY_EPS",
        "SEMISUPNET.COLLAB_MATCHED_SCORE_THRESHOLD",
        "SEMISUPNET.COLLAB_JITTER_QUALITY",
        "SEMISUPNET.COLLAB_JITTER_NUM",
        "SEMISUPNET.COLLAB_JITTER_TOPK",
        "SEMISUPNET.COLLAB_JITTER_POS_SIGMA",
        "SEMISUPNET.COLLAB_JITTER_SCALE_SIGMA",
    }
)


def _cfg_value(cfg, dotted_key):
    value = cfg
    for part in dotted_key.split("."):
        value = getattr(value, part)
    if dotted_key in {
        "INPUT.MIN_SIZE_TRAIN",
        "DATASETS.TRAIN_LABEL",
        "DATASETS.TRAIN_UNLABEL",
        "DATASETS.TEST",
    }:
        return tuple(value)
    return value


def validate_city2bdd_baseline(cfg):
    mismatches = []
    for key, expected in BASELINE_VALUES.items():
        actual = _cfg_value(cfg, key)
        if actual != expected:
            mismatches.append("{}={!r} (expected {!r})".format(key, actual, expected))
    if not cfg.SEMISUPNET.USE_COLLABORATIVE_LABELS:
        mismatches.append("SEMISUPNET.USE_COLLABORATIVE_LABELS must be True")
    if mismatches:
        raise ValueError("City->BDD baseline contract mismatch: " + "; ".join(mismatches))


def is_paper_etct(cfg):
    semisup = cfg.SEMISUPNET
    return (
        semisup.COLLAB_CLASS_MODE == "epsilon"
        and not semisup.COLLAB_SOFT_INCONSISTENT
        and semisup.COLLAB_FUSION_BETA == 0.0
        and semisup.COLLAB_MATCHED_SCORE_THRESHOLD == 0.0
        and not semisup.COLLAB_JITTER_QUALITY
    )


def target_loss_weight(key, cfg):
    if key in {"loss_rpn_loc_pseudo", "loss_box_reg_pseudo"}:
        return cfg.SEMISUPNET.UNSUP_LOSS_WEIGHT
    if key.endswith("_pseudo"):
        return cfg.SEMISUPNET.UNSUP_LOSS_WEIGHT
    return 1.0
