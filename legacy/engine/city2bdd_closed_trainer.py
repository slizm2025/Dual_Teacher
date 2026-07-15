from dinoteacher.engine.city2bdd_closed_contract import validate_closed_city2bdd_contract
from dinoteacher.engine.city2bdd_paper_exact_trainer import PaperExactCityToBDDTrainer
from dinoteacher.engine.city2bdd_provenance import validate_sidecar


class ClosedCityToBDDTrainer(PaperExactCityToBDDTrainer):
    def __init__(self, cfg, wandb_run=None):
        validate_closed_city2bdd_contract(cfg)
        validate_sidecar(
            cfg.SEMISUPNET.LABELER_TARGET_PSEUDOGT,
            artifact_role="expert_pseudo_labels",
            checkpoint_iteration=40000,
        )
        validate_sidecar(
            cfg.SEMISUPNET.ETJC_EXPERT_PROTOTYPES,
            artifact_role="expert_prototypes",
            checkpoint_iteration=20000,
        )
        super().__init__(cfg, wandb_run=wandb_run)
