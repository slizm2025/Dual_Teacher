from dinoteacher.engine.city2bdd_final_contract import (
    validate_final_expert_contract,
    validate_final_online_contract,
)


ONLINE_FUSION_VALUES = {
    "SEMISUPNET.COLLAB_MATCH_IOU": 0.5,
    "SEMISUPNET.COLLAB_TEACHER_UNILATERAL_THRESHOLD": 0.8,
    "SEMISUPNET.COLLAB_FUSION_ALPHA": 1.0,
    "SEMISUPNET.COLLAB_FUSION_BETA": 1.0,
    "SEMISUPNET.COLLAB_SOFT_INCONSISTENT": True,
    "SEMISUPNET.COLLAB_CLASS_MODE": "soft",
    "SEMISUPNET.COLLAB_CLASS_DISCREPANCY_EPS": 0.15,
    "SEMISUPNET.COLLAB_MATCHED_SCORE_THRESHOLD": 0.5,
    "SEMISUPNET.COLLAB_JITTER_QUALITY": True,
    "SEMISUPNET.COLLAB_JITTER_NUM": 5,
    "SEMISUPNET.COLLAB_JITTER_TOPK": 30,
    "SEMISUPNET.COLLAB_JITTER_POS_SIGMA": 0.06,
    "SEMISUPNET.COLLAB_JITTER_SCALE_SIGMA": 0.06,
}

EXPERT_IMPLEMENTATION_VALUES = {
    "SOLVER.IMG_PER_BATCH_LABEL": 8,
    "SOLVER.IMG_PER_BATCH_UNLABEL": 8,
    "SEMISUPNET.BURN_UP_STEP": 100000,
    "SEMISUPNET.EMA_KEEP_RATE": 0.9996,
    "SEMISUPNET.UNSUP_LOSS_WEIGHT": 0.0,
    "SEMISUPNET.SUP_LOSS_WEIGHT": 1.0,
    "SEMISUPNET.ETJC_ENABLE": True,
    "SEMISUPNET.ETJC_PROTO_DIM": 128,
    "SEMISUPNET.ETJC_PROTO_MOMENTUM": 0.999,
}


def _cfg_value(cfg, dotted_key):
    value = cfg
    for part in dotted_key.split("."):
        value = getattr(value, part)
    return value


def _validate_values(cfg, values, label):
    mismatches = []
    for key, expected in values.items():
        actual = _cfg_value(cfg, key)
        if actual != expected:
            mismatches.append("{}={!r} (expected {!r})".format(key, actual, expected))
    if mismatches:
        raise ValueError("{} contract mismatch: {}".format(label, "; ".join(mismatches)))


def validate_release_online_contract(cfg):
    validate_final_online_contract(cfg)
    _validate_values(cfg, ONLINE_FUSION_VALUES, "City->BDD fusion")


def validate_release_expert_contract(cfg):
    validate_final_expert_contract(cfg)
    _validate_values(cfg, EXPERT_IMPLEMENTATION_VALUES, "City->BDD expert implementation")
