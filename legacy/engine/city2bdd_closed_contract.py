from dinoteacher.engine.city2bdd_strict_contract import (
    BASELINE_VALUES,
    validate_city2bdd_baseline,
)


IMPLEMENTATION_VALUES = {
    "MODEL.META_ARCHITECTURE": "DAobjTwoStagePseudoLabGeneralizedRCNN_shortcut",
    "MODEL.PROPOSAL_GENERATOR.NAME": "PseudoLabRPN",
    "MODEL.ROI_HEADS.NAME": "StandardROIHeadsPseudoLab",
    "MODEL.ROI_BOX_HEAD.NUM_FC": 2,
    "MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION": 7,
    "SOLVER.LR_SCHEDULER_NAME": "WarmupTwoStageMultiStepLR",
    "SOLVER.STEPS": (60000, 80000, 90000, 360000),
    "SOLVER.FACTOR_LIST": (1, 1, 1, 1, 1),
    "INPUT.CROP.ENABLED": True,
    "SEMISUPNET.TEACHER_UPDATE_ITER": 1,
    "SEMISUPNET.USE_COLLABORATIVE_LABELS": True,
}


def _cfg_value(cfg, dotted_key):
    value = cfg
    for part in dotted_key.split("."):
        value = getattr(value, part)
    if dotted_key in {"SOLVER.STEPS", "SOLVER.FACTOR_LIST"}:
        return tuple(value)
    return value


def validate_closed_city2bdd_contract(cfg):
    validate_city2bdd_baseline(cfg)
    mismatches = []
    for key, expected in IMPLEMENTATION_VALUES.items():
        actual = _cfg_value(cfg, key)
        if actual != expected:
            mismatches.append("{}={!r} (expected {!r})".format(key, actual, expected))
    if mismatches:
        raise ValueError("City->BDD implementation contract mismatch: " + "; ".join(mismatches))
    return {**BASELINE_VALUES, **IMPLEMENTATION_VALUES}
