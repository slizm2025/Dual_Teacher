#!/usr/bin/env python3
"""Export frozen City->BDD expert prototypes and write the provenance sidecar.

The extraction checkpoint iteration is a parameter (official default 20k); it is
recorded in the sidecar, not enforced. Expert reference deviations are logged.
"""

from detectron2.data import MetadataCatalog
from detectron2.engine import launch
from detectron2.utils import comm

import dinoteacher.data.datasets.builtin  # noqa: F401
import dinoteacher.data.city2bdd_datasets  # noqa: F401
from dinoteacher.engine.city2bdd_contract import diff_expert_contract
from dinoteacher.engine.city2bdd_provenance import write_sidecar
from export_ets_expert_prototypes import build_cfg, main as export_main, parse_args


def main(args):
    cfg = build_cfg(args)
    if comm.is_main_process():
        diffs = diff_expert_contract(cfg)
        if diffs:
            print(
                "[WARNING] expert deviates from reference: "
                + "; ".join("{}={!r} (ref {!r})".format(*d) for d in diffs)
            )
    result = export_main(args)
    if comm.is_main_process():
        num_classes = cfg.MODEL.ROI_HEADS.NUM_CLASSES
        class_names = getattr(MetadataCatalog.get(args.dataset), "thing_classes", None)
        write_sidecar(
            args.output,
            args.checkpoint,
            artifact_role="expert_prototypes",
            checkpoint_iteration=args.checkpoint_iteration,
            num_classes=num_classes,
            class_names=class_names,
            confidence_threshold=cfg.SEMISUPNET.BBOX_THRESHOLD,
        )
    return result


if __name__ == "__main__":
    arguments = parse_args()
    launch(main, arguments.num_gpus, args=(arguments,))
