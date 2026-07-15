#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.engine import default_argument_parser, default_setup, launch
from detectron2.utils.logger import setup_logger

from adapteacher.engine.trainer import ATeacherTrainer, BaselineTrainer
from dinoteacher import add_dinoteacher_config
from dinoteacher.engine.trainer import DINOTeacherTrainer
from dinoteacher.engine.gen_labels import test_and_gen
from dinoteacher.engine.prototype_align import PrototypeNetwork

# hacky way to register
from adapteacher.modeling.meta_arch.rcnn import TwoStagePseudoLabGeneralizedRCNN, DAobjTwoStagePseudoLabGeneralizedRCNN
from adapteacher.modeling.meta_arch.vgg import build_vgg_backbone  # noqa
from adapteacher.modeling.proposal_generator.rpn import PseudoLabRPN
from adapteacher.modeling.roi_heads.roi_heads import StandardROIHeadsPseudoLab
from adapteacher.modeling.meta_arch.ts_ensemble import EnsembleTSModel

import dinoteacher.data.datasets.builtin
from dinoteacher.modeling.meta_arch.dino_vit import build_dino_vit_backbone
from dinoteacher.modeling.meta_arch.rcnn import DAobjTwoStagePseudoLabGeneralizedRCNN_shortcut
from dinoteacher.modeling.roi_heads.roi_heads import SingleScaleROIHeadsPseudoLab
from random import randint


class StrictDetectionCheckpointer(DetectionCheckpointer):
    """Reject partial model loads when predictions will become training labels."""

    def _load_model(self, checkpoint):
        incompatible = super()._load_model(checkpoint)
        missing_keys = list(getattr(incompatible, "missing_keys", []))
        unexpected_keys = list(getattr(incompatible, "unexpected_keys", []))
        incorrect_shapes = list(getattr(incompatible, "incorrect_shapes", []))
        if missing_keys or unexpected_keys or incorrect_shapes:
            raise RuntimeError(
                "Pseudo-label generation requires a complete checkpoint load. "
                "Missing keys: {}; unexpected keys: {}; incorrect shapes: {}".format(
                    missing_keys,
                    unexpected_keys,
                    incorrect_shapes,
                )
            )
        return incompatible


def attach_prototype_heads(cfg, *models):
    """ETJC training checkpoints carry prototype_head weights. Gen/eval builds
    bare models, so attach matching heads or StrictDetectionCheckpointer
    rejects the load over unexpected keys."""
    if not cfg.SEMISUPNET.ETJC_ENABLE:
        return
    for model in models:
        proto_in_dim = model.roi_heads.box_head.output_shape.channels
        model.prototype_head = PrototypeNetwork(
            proto_in_dim,
            cfg.SEMISUPNET.ETJC_PROTO_HIDDEN_DIM,
            cfg.SEMISUPNET.ETJC_PROTO_DIM,
        ).to(model.device)


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    add_dinoteacher_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    # dinoteacher.* loggers are not covered by default_setup; without this,
    # gen_labels progress lines ("Inference done k/N ... ETA") are dropped
    setup_logger(cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="dinoteacher")
    return cfg


def main(args):
    cfg = setup(args)
    if cfg.SEMISUPNET.Trainer == "dinoteacher":
        Trainer = DINOTeacherTrainer
    elif cfg.SEMISUPNET.Trainer == "adapteacher":
        Trainer = ATeacherTrainer
    elif cfg.SEMISUPNET.Trainer == "baseline":
        Trainer = BaselineTrainer
    else:
        raise ValueError("Trainer Name is not found.")

    if args.gen_labels:
        if cfg.SEMISUPNET.Trainer == "dinoteacher" or cfg.SEMISUPNET.Trainer == "adapteacher":
            model = Trainer.build_model(cfg)
            model_teacher = Trainer.build_model(cfg)
            attach_prototype_heads(cfg, model, model_teacher)
            ensem_ts_model = EnsembleTSModel(model_teacher, model)

            StrictDetectionCheckpointer(
                ensem_ts_model, save_dir=cfg.OUTPUT_DIR
            ).resume_or_load(cfg.MODEL.WEIGHTS, resume=args.resume)
            res = test_and_gen(cfg, ensem_ts_model.modelTeacher, parent_build_test_loader=Trainer.build_test_loader, parent_build_evaluator=Trainer.build_evaluator)

        else:
            model = Trainer.build_model(cfg)
            DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
                cfg.MODEL.WEIGHTS, resume=args.resume
            )
            res = Trainer.test(cfg, model)
        return res

    elif args.eval_only:
        if cfg.SEMISUPNET.Trainer == "dinoteacher" or cfg.SEMISUPNET.Trainer == "adapteacher":
            model = Trainer.build_model(cfg)
            model_teacher = Trainer.build_model(cfg)
            attach_prototype_heads(cfg, model, model_teacher)
            ensem_ts_model = EnsembleTSModel(model_teacher, model)

            DetectionCheckpointer(
                ensem_ts_model, save_dir=cfg.OUTPUT_DIR
            ).resume_or_load(cfg.MODEL.WEIGHTS, resume=args.resume)
            res = Trainer.test(cfg, ensem_ts_model.modelTeacher)

        else:
            model = Trainer.build_model(cfg)
            DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
                cfg.MODEL.WEIGHTS, resume=args.resume
            )
            res = Trainer.test(cfg, model)
        return res

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)

    return trainer.train()


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument("--gen-labels", action="store_true", help="evaluate and store predicted instances")
    args = parser.parse_args()
    # args.gen_labels = True
    args.resume = True
    print("Command Line Args:", args)
    url_parts = args.dist_url.rsplit(':',1)
    url_parts[1] = str(randint(0,1000) + int(url_parts[1]))
    args.dist_url = (':').join(url_parts)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )