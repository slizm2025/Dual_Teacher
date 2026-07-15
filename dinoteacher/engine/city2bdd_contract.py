"""Diagnostic contract for the Cityscapes -> BDD100k ETS reproduction.

Philosophy: reference values are for COMPARISON, not enforcement. Every paper
parameter can be set freely via YAML/CLI; the contract only diagnoses how a run
deviates from the reference templates and labels it (a standard mode when it
matches a template exactly, otherwise ``custom_experiment`` with the nearest
template named). Nothing here raises on a value deviation. Only structural
problems that would crash or silently corrupt a run (shape/dim mismatch, class
id out of range, unregistered dataset, unreadable/corrupt artifact, batch not
divisible by the world size) are hard errors, and those live at their point of
use in the trainer / provenance / artifact modules, not here.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Tuple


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


# ---- reference class profiles (paper Sec. 5.2: C->B uses seven shared source
# classes; the eight-class profile is the DT-style reuse setup). NUM_CLASSES may
# be anything; a value outside these profiles is reported as 'custom'. ----
SEVEN_CLASS_PROFILE = {
    "MODEL.ROI_HEADS.NUM_CLASSES": 7,
    "DATASETS.TRAIN_LABEL": ("cityscapes_fine_instance_seg_train_city2bdd",),
    "DATASETS.TRAIN_UNLABEL": ("BDD_day_train_city2bdd",),
    "DATASETS.TEST": ("BDD_day_val_city2bdd",),
}
EIGHT_CLASS_PROFILE = {
    "MODEL.ROI_HEADS.NUM_CLASSES": 8,
    "DATASETS.TRAIN_LABEL": ("cityscapes_fine_instance_seg_train",),
    "DATASETS.TRAIN_UNLABEL": ("BDD_day_train",),
    "DATASETS.TEST": ("BDD_day_val",),
}
CLASS_PROFILES = {"seven": SEVEN_CLASS_PROFILE, "eight": EIGHT_CLASS_PROFILE}

# ---- reference values (Table S7, C->B; Sec. 5.2). Diagnostic only. ----
BASELINE_CORE_VALUES = {
    "INPUT.MIN_SIZE_TRAIN": (600,),
    "INPUT.MIN_SIZE_TEST": 600,
    "MODEL.BACKBONE.NAME": "build_vgg_backbone",
    "SOLVER.BASE_LR": 0.04,
    "SOLVER.IMG_PER_BATCH_LABEL": 8,
    "SOLVER.IMG_PER_BATCH_UNLABEL": 8,
    "SOLVER.MAX_ITER": 100000,
    "SEMISUPNET.BBOX_THRESHOLD": 0.8,
    "SEMISUPNET.BURN_UP_STEP": 20000,
    "SEMISUPNET.EMA_KEEP_RATE": 0.9996,
    "SEMISUPNET.UNSUP_LOSS_WEIGHT": 1.0,
    "SEMISUPNET.SUP_LOSS_WEIGHT": 1.0,
    "SEMISUPNET.USE_FEATURE_ALIGN": False,
    "SEMISUPNET.DIS_LOSS_WEIGHT": 0.0,
    "SEMISUPNET.USE_COLLABORATIVE_LABELS": True,
}

ETJC_VALUES = {
    "SEMISUPNET.ETJC_ENABLE": True,
    "SEMISUPNET.ETJC_PROTO_DIM": 128,
    "SEMISUPNET.ETJC_PROTO_MOMENTUM": 0.999,
    "SEMISUPNET.ETJC_START_ITER": 25000,
    "SEMISUPNET.ETJC_EXPERT_FREEZE_ITER": 20000,
    "SEMISUPNET.ETJC_LOSS_WEIGHT_ES": 0.1,
    "SEMISUPNET.ETJC_LOSS_WEIGHT_TS": 1.0,
    "SEMISUPNET.ETJC_LOSS_WEIGHT_CD": 1.0,
}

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
}

# Fusion reproducing paper Eq.(5)-(7): confidence-only box fusion, epsilon class
# decision, delta'=1.0 (unilateral teacher detections disabled).
PAPER_FUSION_VALUES = {
    "SEMISUPNET.COLLAB_MATCH_IOU": 0.5,
    "SEMISUPNET.COLLAB_TEACHER_UNILATERAL_THRESHOLD": 1.0,
    "SEMISUPNET.COLLAB_FUSION_ALPHA": 1.0,
    "SEMISUPNET.COLLAB_FUSION_BETA": 0.0,
    "SEMISUPNET.COLLAB_SOFT_INCONSISTENT": False,
    "SEMISUPNET.COLLAB_CLASS_MODE": "epsilon",
    "SEMISUPNET.COLLAB_CLASS_DISCREPANCY_EPS": 0.15,
    "SEMISUPNET.COLLAB_MATCHED_SCORE_THRESHOLD": 0.0,
    "SEMISUPNET.COLLAB_JITTER_QUALITY": False,
}

# The three-stage fusion innovation (sole intentional method deviation).
COLLAB3STAGE_FUSION_VALUES = {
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

# Expert (frozen DINOv3 ViT-H+): 592px, 40k. Diagnostic only.
EXPERT_VALUES = {
    "INPUT.MIN_SIZE_TRAIN": (592,),
    "INPUT.MIN_SIZE_TEST": 592,
    "MODEL.BACKBONE.NAME": "build_dino_vit_backbone",
    "SOLVER.MAX_ITER": 40000,
    "SOLVER.IMG_PER_BATCH_LABEL": 8,
    "SOLVER.IMG_PER_BATCH_UNLABEL": 8,
    "SEMISUPNET.BBOX_THRESHOLD": 0.8,
    "SEMISUPNET.BURN_UP_STEP": 100000,
    "SEMISUPNET.EMA_KEEP_RATE": 0.9996,
    "SEMISUPNET.UNSUP_LOSS_WEIGHT": 0.0,
    "SEMISUPNET.SUP_LOSS_WEIGHT": 1.0,
    "SEMISUPNET.DINO_BBONE_MODEL": "dinov3_vith16plus",
    "SEMISUPNET.DINO_BBONE_LR_SCALE": 0.0,
    "SEMISUPNET.DINO_BBONE_PATCH_SIZE": 16,
    "SEMISUPNET.ETJC_ENABLE": True,
    "SEMISUPNET.ETJC_PROTO_DIM": 128,
    "SEMISUPNET.ETJC_PROTO_MOMENTUM": 0.999,
}

# Standard online templates (full key sets) used only to LABEL a run's mode.
ONLINE_TEMPLATES = {
    "paper_baseline": {
        **BASELINE_CORE_VALUES,
        **IMPLEMENTATION_VALUES,
        **ETJC_VALUES,
        **PAPER_FUSION_VALUES,
    },
    "collab3stage": {
        **BASELINE_CORE_VALUES,
        **IMPLEMENTATION_VALUES,
        **ETJC_VALUES,
        **COLLAB3STAGE_FUSION_VALUES,
    },
    "fusion_only_ablation": {
        **BASELINE_CORE_VALUES,
        **IMPLEMENTATION_VALUES,
        "SEMISUPNET.ETJC_ENABLE": False,
        **COLLAB3STAGE_FUSION_VALUES,
    },
}
# Tie-break order when several templates are equally near (fewest diffs). The
# main experiment (collab3stage) wins ties, then the paper baseline, then the
# ablation.
_TEMPLATE_PRIORITY = {"collab3stage": 0, "paper_baseline": 1, "fusion_only_ablation": 2}

_TUPLE_KEYS = {
    "INPUT.MIN_SIZE_TRAIN",
    "DATASETS.TRAIN_LABEL",
    "DATASETS.TRAIN_UNLABEL",
    "DATASETS.TEST",
    "SOLVER.STEPS",
    "SOLVER.FACTOR_LIST",
}

_MISSING = "<missing>"


def _cfg_value(cfg, dotted_key):
    """Read a dotted config key, returning _MISSING if any level is absent
    (custom configs may not define every referenced key)."""
    value = cfg
    for part in dotted_key.split("."):
        if not hasattr(value, part):
            return _MISSING
        value = getattr(value, part)
    if dotted_key in _TUPLE_KEYS and value is not _MISSING:
        try:
            return tuple(value)
        except TypeError:
            return value
    return value


def _diff(cfg, values):
    """Return [(key, actual, expected), ...] for keys whose actual != expected."""
    result = []
    for key, expected in values.items():
        actual = _cfg_value(cfg, key)
        if actual != expected:
            result.append((key, actual, expected))
    return result


def _matches(cfg, values):
    return not _diff(cfg, values)


def is_paper_etct(cfg):
    """Behaviour switch (not a check): paper Eq.(5)-(7) fusion is active."""
    return _matches(cfg, PAPER_FUSION_VALUES)


def detect_class_profile(cfg):
    """Return 'seven'/'eight' when NUM_CLASSES matches a known profile, else
    'custom'. Never raises; runnability of a custom class count is decided at
    load time by the structural checks (dataset thing_classes count, pseudo-label
    class ids and probability width) in the trainer."""
    num_classes = _cfg_value(cfg, "MODEL.ROI_HEADS.NUM_CLASSES")
    for name, profile in CLASS_PROFILES.items():
        if num_classes == profile["MODEL.ROI_HEADS.NUM_CLASSES"]:
            return name
    return "custom"


def _profile_dataset_diffs(cfg, profile):
    """Diagnostic dataset diffs against a known profile; empty for custom."""
    if profile not in CLASS_PROFILES:
        return []
    ref = {
        key: value
        for key, value in CLASS_PROFILES[profile].items()
        if key.startswith("DATASETS.")
    }
    return [("profile", key, actual, expected) for key, actual, expected in _diff(cfg, ref)]


@dataclass
class ContractReport:
    mode: str  # a template name, or "custom_experiment"
    nearest_template: str
    class_profile: str  # "seven" / "eight" / "custom"
    diffs: List[Tuple[str, object, object]] = field(default_factory=list)  # (key, actual, ref)

    @property
    def has_diffs(self):
        return bool(self.diffs)


def build_contract_report(cfg):
    """Diagnose the run against the standard templates. Never raises."""
    profile = detect_class_profile(cfg)
    template_diffs = {name: _diff(cfg, tmpl) for name, tmpl in ONLINE_TEMPLATES.items()}
    exact = [name for name, d in template_diffs.items() if not d]
    if exact:
        mode = nearest = exact[0]
    else:
        nearest = min(
            template_diffs, key=lambda n: (len(template_diffs[n]), _TEMPLATE_PRIORITY[n])
        )
        mode = "custom_experiment"
    prof_diffs = [(key, actual, expected) for _, key, actual, expected in _profile_dataset_diffs(cfg, profile)]
    return ContractReport(
        mode=mode,
        nearest_template=nearest,
        class_profile=profile,
        diffs=template_diffs[nearest] + prof_diffs,
    )


def diff_expert_contract(cfg):
    """Return [(key, actual, expected), ...] for the expert reference. Never
    raises; the expert trains source-only, so only the source split is compared
    for a known profile."""
    profile = detect_class_profile(cfg)
    diffs = _diff(cfg, EXPERT_VALUES)
    if profile in CLASS_PROFILES:
        source = CLASS_PROFILES[profile]["DATASETS.TRAIN_LABEL"]
        diffs += _diff(cfg, {"DATASETS.TRAIN_LABEL": source, "DATASETS.TRAIN_UNLABEL": source})
    return diffs


def validate_cli_syntax(opts):
    """Only structural check on CLI overrides: they must be KEY VALUE pairs.
    Any key/value is allowed (no whitelist)."""
    if len(opts) % 2:
        raise ValueError("CLI overrides must come in KEY VALUE pairs: {!r}".format(opts))


def _fusion_reference(nearest_template):
    return PAPER_FUSION_VALUES if nearest_template == "paper_baseline" else COLLAB3STAGE_FUSION_VALUES


def contract_snapshot(cfg, report):
    """Startup snapshot: per key show actual / reference / *DIFF, plus the mode,
    nearest template and class profile. Returns (text, has_diffs); the caller
    logs at WARNING when has_diffs is True."""
    strict_provenance = _cfg_value(cfg, "SEMISUPNET.STRICT_PROVENANCE")
    etjc_enabled = _cfg_value(cfg, "SEMISUPNET.ETJC_ENABLE") is True

    groups = [("baseline", BASELINE_CORE_VALUES), ("implementation", IMPLEMENTATION_VALUES)]
    if etjc_enabled:
        groups.append(("etjc", ETJC_VALUES))
    else:
        groups.append(("etjc", {"SEMISUPNET.ETJC_ENABLE": False}))
    groups.append(("fusion", _fusion_reference(report.nearest_template)))
    if report.class_profile in CLASS_PROFILES:
        groups.append(
            (
                "profile",
                {k: v for k, v in CLASS_PROFILES[report.class_profile].items()},
            )
        )

    header = (
        "City->BDD contract snapshot\n"
        "  mode              = {}{}\n"
        "  class_profile     = {}\n"
        "  strict_provenance = {!r}".format(
            report.mode,
            "" if report.mode != "custom_experiment" else "  (nearest: {})".format(report.nearest_template),
            report.class_profile,
            strict_provenance,
        )
    )

    diff_lines, matched_lines = [], []
    for label, values in groups:
        for key in sorted(values):
            actual = _cfg_value(cfg, key)
            ref = values[key]
            if actual != ref:
                diff_lines.append("  [{}] {} = {!r}   (ref {!r})   *DIFF".format(label, key, actual, ref))
            else:
                matched_lines.append("  [{}] {} = {!r}".format(label, key, actual))

    if report.class_profile == "custom":
        matched_lines.append(
            "  [profile] MODEL.ROI_HEADS.NUM_CLASSES = {!r}  (custom; datasets: "
            "label={!r} unlabel={!r} test={!r})".format(
                _cfg_value(cfg, "MODEL.ROI_HEADS.NUM_CLASSES"),
                _cfg_value(cfg, "DATASETS.TRAIN_LABEL"),
                _cfg_value(cfg, "DATASETS.TRAIN_UNLABEL"),
                _cfg_value(cfg, "DATASETS.TEST"),
            )
        )

    io_lines = [
        "  [io] OUTPUT_DIR = {!r}".format(_cfg_value(cfg, "OUTPUT_DIR")),
        "  [io] MODEL.WEIGHTS = {!r}".format(_cfg_value(cfg, "MODEL.WEIGHTS")),
        "  [io] SEMISUPNET.LABELER_TARGET_PSEUDOGT = {!r}".format(
            _cfg_value(cfg, "SEMISUPNET.LABELER_TARGET_PSEUDOGT")
        ),
        "  [io] SEMISUPNET.ETJC_EXPERT_PROTOTYPES = {!r}".format(
            _cfg_value(cfg, "SEMISUPNET.ETJC_EXPERT_PROTOTYPES")
        ),
    ]

    lines = [header]
    lines.append("  === diffs from reference ({}) ===".format(len(diff_lines)))
    lines.extend(diff_lines if diff_lines else ["  (none)"])
    lines.append("  === matched ===")
    lines.extend(matched_lines)
    lines.append("  === io ===")
    lines.extend(io_lines)
    return "\n".join(lines), bool(diff_lines)


def target_loss_weight(key, cfg):
    """Eq.(2)/(14): target pseudo losses (classification AND box regression)
    are weighted by lambda_2; the paper does not zero the regression terms."""
    if key.endswith("_pseudo"):
        return cfg.SEMISUPNET.UNSUP_LOSS_WEIGHT
    return 1.0
