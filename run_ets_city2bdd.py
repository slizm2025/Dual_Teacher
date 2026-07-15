#!/usr/bin/env python3
"""Canonical Cityscapes -> BDD100k ETS training entry point.

Any parameter may be set via YAML or the command line; the trainer diagnoses how
the run deviates from the reference templates (startup snapshot) rather than
enforcing them. Only structural problems abort.
"""

from detectron2.engine import default_argument_parser, launch

import dinoteacher.data.datasets.builtin  # noqa: F401
import dinoteacher.data.city2bdd_datasets  # noqa: F401
from dinoteacher.engine.city2bdd_contract import validate_cli_syntax
from dinoteacher.engine.city2bdd_trainer import ETSCityToBDDTrainer
from train_net import setup


def main(args):
    validate_cli_syntax(args.opts)
    cfg = setup(args)
    trainer = ETSCityToBDDTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    arguments = default_argument_parser().parse_args()
    print("Command Line Args:", arguments)
    launch(
        main,
        arguments.num_gpus,
        num_machines=arguments.num_machines,
        machine_rank=arguments.machine_rank,
        dist_url=arguments.dist_url,
        args=(arguments,),
    )
