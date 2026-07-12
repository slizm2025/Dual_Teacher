from enum import Enum
from pathlib import Path

import yaml


STRICT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "ets_city2bdd_strict.yaml"
STRICT_KEYS = (
    "INPUT.MIN_SIZE_TRAIN",
    "MODEL.BACKBONE.NAME",
    "MODEL.ROI_HEADS.NUM_CLASSES",
    "SOLVER.BASE_LR",
    "SOLVER.IMG_PER_BATCH_LABEL",
    "SOLVER.IMG_PER_BATCH_UNLABEL",
    "SOLVER.MAX_ITER",
    "SEMISUPNET.BBOX_THRESHOLD",
    "SEMISUPNET.BURN_UP_STEP",
    "SEMISUPNET.EMA_KEEP_RATE",
    "SEMISUPNET.ETJC_ENABLE",
    "SEMISUPNET.ETJC_PROTO_DIM",
    "SEMISUPNET.ETJC_PROTO_MOMENTUM",
    "SEMISUPNET.ETJC_START_ITER",
    "SEMISUPNET.ETJC_LOSS_WEIGHT_ES",
    "SEMISUPNET.ETJC_LOSS_WEIGHT_TS",
    "SEMISUPNET.ETJC_LOSS_WEIGHT_CD",
    "SEMISUPNET.USE_FEATURE_ALIGN",
)


class TrainingStage(Enum):
    BURN_IN = "burn_in"
    MUTUAL_LEARNING = "mutual_learning"
    PROTOTYPE_ALIGNMENT = "prototype_alignment"


def training_stage(iteration, burn_in, align_start):
    if iteration < burn_in:
        return TrainingStage.BURN_IN
    if iteration < align_start:
        return TrainingStage.MUTUAL_LEARNING
    return TrainingStage.PROTOTYPE_ALIGNMENT


def _mapping_value(mapping, dotted_key):
    value = mapping
    for part in dotted_key.split("."):
        value = value[part]
    return value


def _cfg_value(cfg, dotted_key):
    value = cfg
    for part in dotted_key.split("."):
        value = getattr(value, part)
    return value


def load_strict_profile(path=STRICT_CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    profile = {}
    for key in STRICT_KEYS:
        value = _mapping_value(document, key)
        if key == "INPUT.MIN_SIZE_TRAIN" and isinstance(value, str):
            value = tuple(int(item) for item in value.strip("() ").split(",") if item)
        profile[key] = value
    return profile


def validate_strict_cfg(cfg, path=STRICT_CONFIG_PATH):
    mismatches = []
    for key, expected in load_strict_profile(path).items():
        actual = _cfg_value(cfg, key)
        if key == "INPUT.MIN_SIZE_TRAIN":
            actual = tuple(actual)
        if actual != expected:
            mismatches.append("{}={!r} (expected {!r})".format(key, actual, expected))
    if mismatches:
        raise ValueError("C->B strict baseline mismatch: " + "; ".join(mismatches))
