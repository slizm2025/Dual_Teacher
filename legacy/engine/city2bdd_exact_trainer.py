import torch

from dinoteacher.engine.city2bdd_strict_contract import is_paper_etct
from dinoteacher.engine.city2bdd_strict_trainer import StrictCityToBDDTrainer


class ExactCityToBDDTrainer(StrictCityToBDDTrainer):
    def _teacher_and_expert_labels(self, unlabel_strong, unlabel_weak):
        expert_labels = self.dino_instances_for_batch(unlabel_strong, unlabel_weak)
        self.branch = "unsup_data_weak"
        with torch.no_grad():
            _, _, teacher_detections, _ = self.model_teacher(
                unlabel_weak, branch="unsup_data_weak"
            )
        teacher_detections = self.add_teacher_prob_fields(teacher_detections)

        if is_paper_etct(self.cfg):
            threshold = self.cfg.SEMISUPNET.BBOX_THRESHOLD
            expert_labels = [instances[instances.scores >= threshold] for instances in expert_labels]
            teacher_detections = [
                instances[instances.scores >= threshold] for instances in teacher_detections
            ]

        if self.cfg.SEMISUPNET.COLLAB_JITTER_QUALITY:
            teacher_detections = self.estimate_jitter_quality(
                self.model_teacher, unlabel_weak, teacher_detections
            )
            expert_labels = self.estimate_jitter_quality(
                self.model_teacher, unlabel_weak, expert_labels
            )
        collaborative, _ = self.collaborative_pseudo_labels(
            expert_labels,
            teacher_detections,
            self.cfg.SEMISUPNET.BBOX_THRESHOLD,
        )
        return collaborative, teacher_detections, expert_labels
