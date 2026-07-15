"""
Additional configs for DINO Teacher, based on config.py in Adaptive Teacher.
"""

from detectron2.config import CfgNode as CN


def add_dinoteacher_config(cfg):
    """
    Add config for semisupnet.
    """
    _C = cfg
    _C.TEST.VAL_LOSS = True

    _C.MODEL.RPN.UNSUP_LOSS_WEIGHT = 1.0
    _C.MODEL.RPN.LOSS = "CrossEntropy"
    _C.MODEL.ROI_HEADS.LOSS = "CrossEntropy"

    _C.SOLVER.IMG_PER_BATCH_LABEL = 1
    _C.SOLVER.IMG_PER_BATCH_UNLABEL = 1
    _C.SOLVER.FACTOR_LIST = (1,)

    _C.DATASETS.TRAIN_LABEL = ("coco_2017_train",)
    _C.DATASETS.TRAIN_UNLABEL = ("coco_2017_train",)
    _C.DATASETS.CROSS_DATASET = True
    _C.TEST.EVALUATOR = "COCOeval"

    _C.SEMISUPNET = CN()

    # Output dimension of the MLP projector after `res5` block
    _C.SEMISUPNET.MLP_DIM = 128

    # Semi-supervised training
    _C.SEMISUPNET.Trainer = "ateacher"
    _C.SEMISUPNET.BBOX_THRESHOLD = 0.7
    _C.SEMISUPNET.PSEUDO_BBOX_SAMPLE = "thresholding"
    _C.SEMISUPNET.TEACHER_UPDATE_ITER = 1
    _C.SEMISUPNET.BURN_UP_STEP = 12000
    _C.SEMISUPNET.EMA_KEEP_RATE = 0.0
    _C.SEMISUPNET.UNSUP_LOSS_WEIGHT = 4.0
    _C.SEMISUPNET.SUP_LOSS_WEIGHT = 0.5
    _C.SEMISUPNET.LOSS_WEIGHT_TYPE = "standard"
    _C.SEMISUPNET.DIS_TYPE = "res4"
    _C.SEMISUPNET.DIS_LOSS_WEIGHT = 0.1

    # dataloader
    # supervision level
    _C.DATALOADER.SUP_PERCENT = 100.0  # 5 = 5% dataset as labeled set
    _C.DATALOADER.RANDOM_DATA_SEED = 0  # random seed to read data
    _C.DATALOADER.RANDOM_DATA_SEED_PATH = "dataseed/COCO_supervision.txt"

    _C.EMAMODEL = CN()
    _C.EMAMODEL.SUP_CONSIST = True


    # DINO Teacher alignment
    _C.SEMISUPNET.USE_FEATURE_ALIGN = False
    _C.SEMISUPNET.FEATURE_ALIGN_LAYER = 'res4'
    _C.SEMISUPNET.ALIGN_MODEL = "dinov2_vitb14" 
    _C.SEMISUPNET.DINO_PATCH_SIZE = 14
    _C.SEMISUPNET.ALIGN_HEAD_TYPE = "attention"  # attention, MLP, MLP3, linear
    _C.SEMISUPNET.ALIGN_HEAD_PROJ_DIM = 1024
    _C.SEMISUPNET.ALIGN_PROJ_GELU = False
    _C.SEMISUPNET.ALIGN_HEAD_NORMALIZE = True
    _C.SEMISUPNET.ALIGN_EASY_ONLY = True
    _C.SEMISUPNET.FEATURE_ALIGN_TARGET_START = 5000
    _C.SEMISUPNET.FEATURE_ALIGN_LOSS_WEIGHT = 1.0
    _C.SEMISUPNET.FEATURE_ALIGN_LOSS_WEIGHT_TARGET = 1.0

    # Strict artifact provenance (sha256 sidecars binding pseudo labels/prototypes
    # to their expert checkpoint). True = paper-faithful pipeline (7-class,
    # regenerated artifacts). False = reuse externally generated artifacts (e.g.
    # an existing 8-class labeller and BDD pseudo labels); the trainer then skips
    # sidecar/score/width validation and logs a prominent non-baseline warning.
    _C.SEMISUPNET.STRICT_PROVENANCE = True

    # DINO Teacher Labels
    _C.SEMISUPNET.LABELER_TARGET_PSEUDOGT = None
    _C.SEMISUPNET.LABELER_PSEUDOGT_SWAP = None
    _C.SEMISUPNET.LABELER_PSEUDOGT_SWAP_ITER = 100000
    _C.SEMISUPNET.USE_COLLABORATIVE_LABELS = False
    _C.SEMISUPNET.COLLAB_MATCH_IOU = 0.5
    # A value of 1.0 intentionally disables teacher-only detections; lower it
    # when the EMA teacher should supplement expert misses.
    _C.SEMISUPNET.COLLAB_TEACHER_UNILATERAL_THRESHOLD = 1.0
    _C.SEMISUPNET.COLLAB_FUSION_ALPHA = 1.0
    _C.SEMISUPNET.COLLAB_FUSION_BETA = 1.0
    _C.SEMISUPNET.COLLAB_SOFT_INCONSISTENT = True
    # Class decision for matched-but-inconsistent detections:
    #   "soft"    - fuse class distributions and train with a soft label (ours)
    #   "epsilon" - paper Eq.(6): teacher class iff teacher_score - expert_score >= eps
    _C.SEMISUPNET.COLLAB_CLASS_MODE = "soft"
    _C.SEMISUPNET.COLLAB_CLASS_DISCREPANCY_EPS = 0.15
    # Minimum fused confidence for matched expert-teacher pairs. Lower than
    # BBOX_THRESHOLD on purpose: cross-model agreement lowers the bar, but
    # pairs of two weak detections are still rejected.
    _C.SEMISUPNET.COLLAB_MATCHED_SCORE_THRESHOLD = 0.5
    _C.SEMISUPNET.COLLAB_JITTER_QUALITY = False
    _C.SEMISUPNET.COLLAB_JITTER_NUM = 5
    _C.SEMISUPNET.COLLAB_JITTER_TOPK = 30
    _C.SEMISUPNET.COLLAB_JITTER_POS_SIGMA = 0.06
    _C.SEMISUPNET.COLLAB_JITTER_SCALE_SIGMA = 0.06

    # Expert-Teacher Joint Consolidating (ETJC, paper Sec. 4.3)
    _C.SEMISUPNET.ETJC_ENABLE = False
    _C.SEMISUPNET.ETJC_PROTO_DIM = 128
    _C.SEMISUPNET.ETJC_PROTO_HIDDEN_DIM = 256
    _C.SEMISUPNET.ETJC_PROTO_MOMENTUM = 0.999
    # Iteration to start the prototype alignment losses (paper: 25000)
    _C.SEMISUPNET.ETJC_START_ITER = 25000
    # Expert prototypes accumulate online (from expert pseudo boxes) until this
    # iteration, then freeze as the fixed alignment target (paper: frozen from
    # 20000-th iteration; here they warm up during mutual learning).
    _C.SEMISUPNET.ETJC_EXPERT_FREEZE_ITER = 25000
    # Optional path to offline-extracted expert prototypes (torch.save'd dict
    # with "prototypes" (K,d) and "confidence" (K,)). Overrides online warm-up.
    _C.SEMISUPNET.ETJC_EXPERT_PROTOTYPES = ""
    # Loss weights lambda_3..lambda_5 in Eq. (14)
    _C.SEMISUPNET.ETJC_LOSS_WEIGHT_ES = 1.0
    _C.SEMISUPNET.ETJC_LOSS_WEIGHT_TS = 1.0
    _C.SEMISUPNET.ETJC_LOSS_WEIGHT_CD = 1.0

    # DINO ViT Backbone
    _C.SEMISUPNET.DINO_BBONE_MODEL = "dinov2_vitl14"
    _C.SEMISUPNET.DINO_BBONE_LR_SCALE = 0.0     # 0.0 = frozen backbone
    _C.SEMISUPNET.DINO_BBONE_HUB_DIR = ""
    _C.SEMISUPNET.DINO_BBONE_HUB_MODEL = ""
    _C.SEMISUPNET.DINO_BBONE_WEIGHTS = ""
    _C.SEMISUPNET.DINO_BBONE_EMBED_DIM = 1280
    _C.SEMISUPNET.DINO_BBONE_PATCH_SIZE = 16
