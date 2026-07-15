from dinoteacher.engine.city2bdd_closed_contract import validate_closed_city2bdd_contract


ONLINE_FINAL_VALUES = {
    "INPUT.MIN_SIZE_TEST": 600,
}

EXPERT_FINAL_VALUES = {
    "INPUT.MIN_SIZE_TRAIN": (592,),
    "INPUT.MIN_SIZE_TEST": 592,
    "MODEL.BACKBONE.NAME": "build_dino_vit_backbone",
    "MODEL.ROI_HEADS.NUM_CLASSES": 7,
    "SOLVER.MAX_ITER": 40000,
    "DATASETS.TRAIN_LABEL": ("cityscapes_fine_instance_seg_train_city2bdd",),
    "DATASETS.TRAIN_UNLABEL": ("cityscapes_fine_instance_seg_train_city2bdd",),
    "SEMISUPNET.BBOX_THRESHOLD": 0.8,
    "SEMISUPNET.DINO_BBONE_MODEL": "dinov3_vith16plus",
    "SEMISUPNET.DINO_BBONE_LR_SCALE": 0.0,
    "SEMISUPNET.DINO_BBONE_PATCH_SIZE": 16,
}


def _cfg_value(cfg, dotted_key):
    value = cfg
    for part in dotted_key.split("."):
        value = getattr(value, part)
    if dotted_key in {
        "INPUT.MIN_SIZE_TRAIN",
        "DATASETS.TRAIN_LABEL",
        "DATASETS.TRAIN_UNLABEL",
    }:
        return tuple(value)
    return value


def _validate_values(cfg, values, label):
    mismatches = []
    for key, expected in values.items():
        actual = _cfg_value(cfg, key)
        if actual != expected:
            mismatches.append("{}={!r} (expected {!r})".format(key, actual, expected))
    if mismatches:
        raise ValueError("{} contract mismatch: {}".format(label, "; ".join(mismatches)))


def validate_final_online_contract(cfg):
    validate_closed_city2bdd_contract(cfg)
    _validate_values(cfg, ONLINE_FINAL_VALUES, "City->BDD online")


def validate_final_expert_contract(cfg):
    _validate_values(cfg, EXPERT_FINAL_VALUES, "City->BDD expert")
