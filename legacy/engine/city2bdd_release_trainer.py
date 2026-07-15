from dinoteacher.engine.city2bdd_final_trainer import FinalCityToBDDTrainer
from dinoteacher.engine.city2bdd_release_contract import validate_release_online_contract
from dinoteacher.engine.city2bdd_release_provenance import validate_release_sidecar


class ReleaseCityToBDDTrainer(FinalCityToBDDTrainer):
    def __init__(self, cfg, wandb_run=None):
        validate_release_online_contract(cfg)
        validate_release_sidecar(
            cfg.SEMISUPNET.LABELER_TARGET_PSEUDOGT,
            artifact_role="expert_pseudo_labels",
            checkpoint_iteration=40000,
        )
        validate_release_sidecar(
            cfg.SEMISUPNET.ETJC_EXPERT_PROTOTYPES,
            artifact_role="expert_prototypes",
            checkpoint_iteration=20000,
        )
        super().__init__(cfg, wandb_run=wandb_run)
        for image_id, record in self.dino_pseudogt.items():
            instances = record["instances_dino"]
            if len(instances) and float(instances.scores.min()) < 0.8:
                raise ValueError(
                    "expert pseudo labels below 0.8 remain for image {}".format(image_id)
                )
