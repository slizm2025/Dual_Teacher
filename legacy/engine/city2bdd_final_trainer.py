from detectron2.utils import comm

from dinoteacher.engine.city2bdd_closed_trainer import ClosedCityToBDDTrainer
from dinoteacher.engine.city2bdd_final_contract import validate_final_online_contract
from dinoteacher.engine.expert_artifact import load_artifact


class FinalCityToBDDTrainer(ClosedCityToBDDTrainer):
    def __init__(self, cfg, wandb_run=None):
        validate_final_online_contract(cfg)
        if comm.get_world_size() != 4:
            raise ValueError(
                "strict City->BDD reproduction requires 4 processes, got {}".format(
                    comm.get_world_size()
                )
            )
        artifact = load_artifact(cfg.SEMISUPNET.ETJC_EXPERT_PROTOTYPES)
        errors = []
        if artifact.confidence_threshold != 0.8:
            errors.append("confidence_threshold={!r}".format(artifact.confidence_threshold))
        if artifact.momentum != 0.999:
            errors.append("momentum={!r}".format(artifact.momentum))
        if artifact.config.dino_model != "dinov3_vith16plus":
            errors.append("dino_model={!r}".format(artifact.config.dino_model))
        if artifact.config.backbone_name != "build_dino_vit_backbone":
            errors.append("backbone_name={!r}".format(artifact.config.backbone_name))
        if errors:
            raise ValueError("expert prototype artifact mismatch: " + "; ".join(errors))

        super().__init__(cfg, wandb_run=wandb_run)
        for image_id, record in self.dino_pseudogt.items():
            instances = record["instances_dino"]
            if len(instances) and int(instances.pred_classes.max()) >= 7:
                raise ValueError("pseudo labels contain non-shared class for image {}".format(image_id))
            if instances.has("class_probs") and instances.class_probs.shape[1] != 7:
                raise ValueError(
                    "pseudo-label probability width is {} for image {}, expected 7".format(
                        instances.class_probs.shape[1], image_id
                    )
                )
