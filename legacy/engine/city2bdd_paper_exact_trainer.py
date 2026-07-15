import torch

from dinoteacher.engine.city2bdd_exact_trainer import ExactCityToBDDTrainer
from dinoteacher.engine.prototype_align import (
    batch_class_prototypes,
    prototype_alignment_loss,
)


class PaperExactCityToBDDTrainer(ExactCityToBDDTrainer):
    def _etjc_losses(self, source_data, target_instances, teacher_dets, expert_labels):
        losses = super()._etjc_losses(
            source_data, target_instances, teacher_dets, expert_labels
        )
        losses.pop("loss_proto_cd", None)

        if (
            "supervised" not in self._proto_feats
            or "supervised_target" not in self._proto_feats
            or not target_instances
            or not all("instances" in item for item in source_data)
        ):
            return losses

        student = self.model_student_ref
        device = torch.device(student.device)
        source_instances = [item["instances"].to(device) for item in source_data]
        if not sum(len(item) for item in source_instances) or not sum(
            len(item) for item in target_instances
        ):
            return losses

        source_features = self._prototype_project(
            student,
            self._proto_feats["supervised"],
            [item.gt_boxes for item in source_instances],
        )
        source_scores = torch.cat(
            [item.gt_boxes.tensor.new_ones(len(item)) for item in source_instances]
        )
        source_classes = torch.cat([item.gt_classes for item in source_instances])

        target_features = self._prototype_project(
            student,
            self._proto_feats["supervised_target"],
            [item.gt_boxes for item in target_instances],
        )
        target_scores = torch.cat(
            [self._instance_score_field(item) for item in target_instances]
        ).to(device)
        target_classes = torch.cat([item.gt_classes for item in target_instances]).to(device)

        num_classes = self.cfg.MODEL.ROI_HEADS.NUM_CLASSES
        source_prototypes, source_confidence = batch_class_prototypes(
            source_features, source_scores, source_classes, num_classes
        )
        target_prototypes, target_confidence = batch_class_prototypes(
            target_features, target_scores, target_classes, num_classes
        )
        cross_domain = prototype_alignment_loss(
            source_prototypes,
            source_confidence > 0,
            target_prototypes,
            target_confidence > 0,
        )
        if cross_domain is not None:
            losses["loss_proto_cd"] = cross_domain
        return losses
