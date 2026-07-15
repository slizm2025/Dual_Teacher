#!/usr/bin/env python3

import argparse

from dinoteacher.engine.city2bdd_release_provenance import write_release_sidecar


def parse_args():
    parser = argparse.ArgumentParser(description="Write a release City->BDD sidecar")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--role", required=True, choices=("expert_pseudo_labels", "expert_prototypes"))
    parser.add_argument("--checkpoint-iteration", required=True, type=int)
    parser.add_argument("--confidence-threshold", type=float, default=0.8)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    write_release_sidecar(
        args.artifact,
        args.checkpoint,
        args.role,
        args.checkpoint_iteration,
        confidence_threshold=args.confidence_threshold,
    )
