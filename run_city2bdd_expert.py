#!/usr/bin/env python3
"""Canonical City->BDD expert entry point: source-only training and, with
--gen-labels, BDD pseudo-label generation from the EMA teacher."""

import datetime
import logging
from random import randint

import detectron2.utils.comm as comm
import torch.distributed as dist
import torch.distributed.distributed_c10d as dist_c10d
from detectron2.engine import default_argument_parser, launch

import dinoteacher.data.datasets.builtin  # noqa: F401
import dinoteacher.data.city2bdd_datasets  # noqa: F401
from adapteacher.modeling.meta_arch.ts_ensemble import EnsembleTSModel
from dinoteacher.engine.city2bdd_contract import (
    diff_expert_contract,
    validate_cli_syntax,
)
from dinoteacher.engine.gen_labels import test_and_gen
from dinoteacher.engine.trainer import DINOTeacherTrainer
from train_net import StrictDetectionCheckpointer, attach_prototype_heads, setup

# Multi-GPU gen-labels finishes ranks at different times (ViT-H ~2s/iter).
# Detectron2 object collectives use a Gloo group from new_group(); both NCCL and
# Gloo default to a 30-minute process-group timeout that is shorter than that skew.
_PROCESS_GROUP_TIMEOUT = datetime.timedelta(hours=6)


def _patch_process_group_timeout(timeout=_PROCESS_GROUP_TIMEOUT):
    """Raise default timeouts for init_process_group and new_group (NCCL + Gloo)."""
    if getattr(dist.init_process_group, "_dual_teacher_long_timeout", False):
        return

    # Object collectives (all_gather_object / gather_object) go through Gloo groups
    # created with new_group(), which reads this default when timeout is omitted.
    if hasattr(dist_c10d, "default_pg_timeout"):
        dist_c10d.default_pg_timeout = timeout
    if hasattr(dist_c10d, "default_pg_nccl_timeout"):
        dist_c10d.default_pg_nccl_timeout = timeout

    original_init_process_group = dist.init_process_group
    original_new_group = dist.new_group

    def init_process_group_with_long_timeout(*args, **kwargs):
        kwargs.setdefault("timeout", timeout)
        return original_init_process_group(*args, **kwargs)

    def new_group_with_long_timeout(*args, **kwargs):
        kwargs.setdefault("timeout", timeout)
        return original_new_group(*args, **kwargs)

    init_process_group_with_long_timeout._dual_teacher_long_timeout = True
    new_group_with_long_timeout._dual_teacher_long_timeout = True
    dist.init_process_group = init_process_group_with_long_timeout
    dist.new_group = new_group_with_long_timeout
    print(
        "[Dual_Teacher] process-group timeout set to {} for init_process_group/new_group".format(
            timeout
        ),
        flush=True,
    )


def main(args):
    validate_cli_syntax(args.opts)
    cfg = setup(args)
    world_size = comm.get_world_size()
    if comm.is_main_process():
        diffs = diff_expert_contract(cfg)
        if diffs:
            logging.getLogger(__name__).warning(
                "City->BDD expert deviates from reference: %s",
                "; ".join("{}={!r} (ref {!r})".format(*d) for d in diffs),
            )
        if world_size != 4:
            logging.getLogger(__name__).warning(
                "City->BDD expert paper uses 4 GPUs; running on %d.", world_size
            )
        if args.gen_labels and world_size > 1:
            logging.getLogger(__name__).info(
                "Using process-group timeout %s for multi-GPU pseudo-label generation.",
                _PROCESS_GROUP_TIMEOUT,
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
    _patch_process_group_timeout()
    launch(
        main,
        arguments.num_gpus,
        num_machines=arguments.num_machines,
        machine_rank=arguments.machine_rank,
        dist_url=arguments.dist_url,
        args=(arguments,),
    )
