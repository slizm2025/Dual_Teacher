#!/usr/bin/env python3

from detectron2.engine import launch
from detectron2.utils import comm

import dinoteacher.data.datasets.builtin  # noqa: F401
import dinoteacher.data.city2bdd_datasets  # noqa: F401
from dinoteacher.engine.city2bdd_release_contract import validate_release_expert_contract
from dinoteacher.engine.city2bdd_release_provenance import write_release_sidecar
from export_ets_expert_prototypes import build_cfg, main as export_main, parse_args


def main(args):
    validate_release_expert_contract(build_cfg(args))
    result = export_main(args)
    if comm.is_main_process():
        write_release_sidecar(
            args.output,
            args.checkpoint,
            artifact_role="expert_prototypes",
            checkpoint_iteration=args.checkpoint_iteration,
        )
    return result


if __name__ == "__main__":
    arguments = parse_args()
    launch(main, arguments.num_gpus, args=(arguments,))
