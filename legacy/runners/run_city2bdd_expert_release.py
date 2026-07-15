#!/usr/bin/env python3

from random import randint

import detectron2.utils.comm as comm
from detectron2.engine import default_argument_parser, launch

import dinoteacher.data.datasets.builtin  # noqa: F401
import dinoteacher.data.city2bdd_datasets  # noqa: F401
from adapteacher.modeling.meta_arch.ts_ensemble import EnsembleTSModel
from dinoteacher.engine.city2bdd_release_contract import validate_release_expert_contract
from dinoteacher.engine.gen_labels import test_and_gen
from dinoteacher.engine.trainer import DINOTeacherTrainer
from train_net import StrictDetectionCheckpointer, attach_prototype_heads, setup


def main(args):
    cfg = setup(args)
    validate_release_expert_contract(cfg)
    if comm.get_world_size() != 4:
        raise ValueError(
            "release expert reproduction requires 4 processes, got {}".format(
                comm.get_world_size()
            )
        )
    if args.gen_labels:
        student = DINOTeacherTrainer.build_model(cfg)
        teacher = DINOTeacherTrainer.build_model(cfg)
        attach_prototype_heads(cfg, student, teacher)
        ensemble = EnsembleTSModel(teacher, student)
        StrictDetectionCheckpointer(ensemble, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        return test_and_gen(
            cfg,
            ensemble.modelTeacher,
            parent_build_test_loader=DINOTeacherTrainer.build_test_loader,
            parent_build_evaluator=DINOTeacherTrainer.build_evaluator,
        )
    trainer = DINOTeacherTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument("--gen-labels", action="store_true")
    arguments = parser.parse_args()
    url_parts = arguments.dist_url.rsplit(":", 1)
    url_parts[1] = str(randint(0, 1000) + int(url_parts[1]))
    arguments.dist_url = ":".join(url_parts)
    print("Command Line Args:", arguments)
    launch(
        main,
        arguments.num_gpus,
        num_machines=arguments.num_machines,
        machine_rank=arguments.machine_rank,
        dist_url=arguments.dist_url,
        args=(arguments,),
    )
