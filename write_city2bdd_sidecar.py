#!/usr/bin/env python3

import argparse

from dinoteacher.engine.city2bdd_provenance import write_sidecar


def parse_args():
    parser = argparse.ArgumentParser(description="Write a City->BDD artifact sidecar")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--role", required=True, choices=("expert_pseudo_labels", "expert_prototypes")
    )
    parser.add_argument("--checkpoint-iteration", required=True, type=int)
    parser.add_argument("--num-classes", required=True, type=int)
    parser.add_argument("--class-names", nargs="*", default=None)
    parser.add_argument("--confidence-threshold", type=float, default=0.8)
    parser.add_argument("--model-role", default="ema_teacher")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    write_sidecar(
        args.artifact,
        args.checkpoint,
        artifact_role=args.role,
        checkpoint_iteration=args.checkpoint_iteration,
        num_classes=args.num_classes,
        class_names=args.class_names,
        confidence_threshold=args.confidence_threshold,
        model_role=args.model_role,
    )
