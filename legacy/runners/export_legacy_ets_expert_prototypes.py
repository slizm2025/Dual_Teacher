#!/usr/bin/env python3

import argparse
import json
import os

import torch
from detectron2.engine import launch
from detectron2.utils import comm

from adapteacher.modeling.meta_arch.ts_ensemble import EnsembleTSModel
from dinoteacher.checkpoint.detection_checkpoint import DetectionTSCheckpointer
from dinoteacher.engine.expert_artifact import (
    ExpertConfigSummary,
    build_artifact,
    save_artifact,
)
from dinoteacher.engine.prototype_align import PrototypeBank
from dinoteacher.engine.trainer import DINOTeacherTrainer
from export_ets_expert_prototypes import (
    attach_prototype_head,
    build_cfg,
    checkpoint_has_prototype_head,
    extract_records,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export ETS prototypes from a legacy expert checkpoint"
    )
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default="BDD_day_train")
    parser.add_argument("--checkpoint-iteration", type=int, default=20000)
    parser.add_argument("--prototype-head-seed", type=int, default=2026)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def initialize_legacy_heads(student, teacher, cfg, seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    attach_prototype_head(student, cfg)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    attach_prototype_head(teacher, cfg)


def save_provenance(path, args):
    metadata_path = path + ".provenance.json"
    with open(metadata_path, "w", encoding="utf-8") as stream:
        json.dump(
            {
                "prototype_head_source": "deterministic_initialization",
                "prototype_head_seed": args.prototype_head_seed,
                "expert_checkpoint": os.path.abspath(args.checkpoint),
                "checkpoint_iteration": args.checkpoint_iteration,
                "dataset": args.dataset,
                "limitation": (
                    "The legacy checkpoint has no trained prototype head; "
                    "this artifact uses a deterministic random projection."
                ),
            },
            stream,
            indent=2,
        )


def main(args):
    if args.checkpoint_iteration != 20000:
        raise ValueError("legacy C->B prototype export requires iteration 20000")
    if checkpoint_has_prototype_head(args.checkpoint):
        raise RuntimeError(
            "checkpoint already contains prototype_head; use export_ets_expert_prototypes.py"
        )
    cfg = build_cfg(args)
    student = DINOTeacherTrainer.build_model(cfg)
    teacher = DINOTeacherTrainer.build_model(cfg)
    initialize_legacy_heads(student, teacher, cfg, args.prototype_head_seed)
    ensemble = EnsembleTSModel(teacher, student)
    incompatible = DetectionTSCheckpointer(ensemble).load(args.checkpoint)
    unexpected = [
        key
        for key in getattr(incompatible, "unexpected_keys", [])
        if "prototype_head" not in key
    ]
    if unexpected:
        raise RuntimeError("unexpected checkpoint keys: {}".format(unexpected))
    local_records = extract_records(cfg, ensemble.modelTeacher, args.dataset)
    gathered = comm.gather(local_records, dst=0)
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
    save_provenance(args.output, args)


if __name__ == "__main__":
    arguments = parse_args()
    launch(main, arguments.num_gpus, args=(arguments,))
