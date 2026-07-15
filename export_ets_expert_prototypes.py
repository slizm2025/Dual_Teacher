#!/usr/bin/env python3

import argparse
import os

import torch
from detectron2.config import get_cfg
from detectron2.data import build_detection_test_loader
from detectron2.engine import launch
from detectron2.structures import Boxes
from detectron2.utils import comm

from adapteacher.modeling.meta_arch.ts_ensemble import EnsembleTSModel
from dinoteacher import add_dinoteacher_config
from dinoteacher.checkpoint.detection_checkpoint import DetectionTSCheckpointer
from dinoteacher.engine.expert_artifact import (
    ExpertConfigSummary,
    build_artifact,
    save_artifact,
)
from dinoteacher.engine.prototype_align import PrototypeBank, PrototypeNetwork
from dinoteacher.engine.trainer import DINOTeacherTrainer

import dinoteacher.data.datasets.builtin  # noqa: F401
from dinoteacher.modeling.meta_arch.dino_vit import build_dino_vit_backbone  # noqa: F401
from dinoteacher.modeling.meta_arch.rcnn import DAobjTwoStagePseudoLabGeneralizedRCNN_shortcut  # noqa: F401
from dinoteacher.modeling.roi_heads.roi_heads import SingleScaleROIHeadsPseudoLab  # noqa: F401


def parse_args():
    parser = argparse.ArgumentParser(description="Export strict ETS expert prototypes")
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default="BDD_day_train")
    parser.add_argument("--checkpoint-iteration", type=int, default=20000)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def build_cfg(args):
    cfg = get_cfg()
    add_dinoteacher_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.DATASETS.TEST = (args.dataset,)
    cfg.freeze()
    return cfg


def attach_prototype_head(model, cfg):
    input_dim = model.roi_heads.box_head.output_shape.channels
    model.prototype_head = PrototypeNetwork(
        input_dim,
        cfg.SEMISUPNET.ETJC_PROTO_HIDDEN_DIM,
        cfg.SEMISUPNET.ETJC_PROTO_DIM,
    ).to(torch.device(model.device))


def checkpoint_has_prototype_head(path):
    checkpoint = torch.load(path, map_location="cpu")
    return any("prototype_head" in key for key in checkpoint.get("model", checkpoint))


@torch.no_grad()
def extract_records(cfg, model, dataset):
    model.eval()
    records = []
    for inputs in build_detection_test_loader(cfg, dataset):
        for input_item, output in zip(inputs, model(inputs)):
            instances = output["instances"]
            instances = instances[instances.scores >= cfg.SEMISUPNET.BBOX_THRESHOLD]
            if not len(instances):
                records.append((input_item["image_id"], None))
                continue
            images = model.preprocess_image([input_item])
            features = model.backbone(images.tensor)
            roi = model.roi_heads
            pooled = roi.box_pooler(
                [features[name] for name in roi.box_in_features],
                [Boxes(instances.pred_boxes.tensor)],
            )
            projected = model.prototype_head(roi.box_head(pooled))
            records.append(
                (
                    input_item["image_id"],
                    (projected.cpu(), instances.scores.cpu(), instances.pred_classes.cpu()),
                )
            )
    return records


def main(args):
    # The prototype-extraction iteration is a parameter (the official default is
    # 20k, Table S7); it is recorded in the sidecar, not enforced here.
    if not checkpoint_has_prototype_head(args.checkpoint):
        raise RuntimeError("expert checkpoint is missing prototype_head weights")
    cfg = build_cfg(args)
    if cfg.SEMISUPNET.BURN_UP_STEP >= cfg.SOLVER.MAX_ITER:
        # [NEEDS VERIFICATION / BLOCKING for the full ETJC method] With burn-in
        # >= max-iter the expert only ever runs source detection loss, so the
        # prototype projection MLP receives no semantic gradient (only the DDP
        # zero-anchor) and drifts under weight decay. These prototypes therefore
        # come from an effectively untrained head. The paper says the expert's
        # prototype network is "pre-trained on labeled source data" but does not
        # disclose the objective, so none is invented here. Fusion-only runs do
        # not use prototypes and are unaffected.
        print(
            "\n[WARNING] Expert BURN_UP_STEP ({}) >= MAX_ITER ({}): the prototype "
            "projection head was never trained; exported prototypes reflect an "
            "untrained MLP. The full ETJC method is NOT paper-faithful until the "
            "expert prototype training objective is defined.\n".format(
                cfg.SEMISUPNET.BURN_UP_STEP, cfg.SOLVER.MAX_ITER
            )
        )
    student = DINOTeacherTrainer.build_model(cfg)
    teacher = DINOTeacherTrainer.build_model(cfg)
    attach_prototype_head(student, cfg)
    attach_prototype_head(teacher, cfg)
    ensemble = EnsembleTSModel(teacher, student)
    incompatible = DetectionTSCheckpointer(ensemble).load(args.checkpoint)
    if any("prototype_head" in key for key in getattr(incompatible, "missing_keys", [])):
        raise RuntimeError("prototype_head weights did not load completely")
    gathered = comm.gather(extract_records(cfg, ensemble.modelTeacher, args.dataset), dst=0)
    if not comm.is_main_process():
        return
    records = sorted(
        (record for rank_records in gathered for record in rank_records),
        key=lambda record: str(record[0]),
    )
    bank = PrototypeBank(
        cfg.MODEL.ROI_HEADS.NUM_CLASSES,
        cfg.SEMISUPNET.ETJC_PROTO_DIM,
        cfg.SEMISUPNET.ETJC_PROTO_MOMENTUM,
    )
    for _, payload in records:
        if payload is not None:
            bank.update(*payload)
    config = ExpertConfigSummary(
        backbone_name=cfg.MODEL.BACKBONE.NAME,
        num_classes=cfg.MODEL.ROI_HEADS.NUM_CLASSES,
        dino_model=cfg.SEMISUPNET.DINO_BBONE_MODEL,
        prototype_dim=cfg.SEMISUPNET.ETJC_PROTO_DIM,
    )
    artifact = build_artifact(
        bank,
        args.dataset,
        args.checkpoint_iteration,
        os.path.abspath(args.checkpoint),
        cfg.SEMISUPNET.BBOX_THRESHOLD,
        config,
    )
    save_artifact(artifact, args.output)


if __name__ == "__main__":
    arguments = parse_args()
    launch(main, arguments.num_gpus, args=(arguments,))
