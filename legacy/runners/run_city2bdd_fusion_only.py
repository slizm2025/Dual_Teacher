#!/usr/bin/env python3

from detectron2.engine import default_argument_parser, launch

from train_net import setup
from dinoteacher.engine.city2bdd_fusion_trainer import CityToBDDFusionTrainer


def main(args):
    cfg = setup(args)
    trainer = CityToBDDFusionTrainer(cfg)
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
