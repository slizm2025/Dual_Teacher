import logging
import os
import time

import torch

from dinoteacher.engine.city2bdd_strict_contract import (
    TrainingStage,
    target_loss_weight,
    training_stage,
    validate_city2bdd_baseline,
)
from dinoteacher.engine.expert_artifact import (
    PrototypeBanksCheckpoint,
    artifact_bank,
    load_artifact,
    validate_artifact,
)
from dinoteacher.engine.trainer import DINOTeacherTrainer


class StrictCityToBDDTrainer(DINOTeacherTrainer):
    def __init__(self, cfg, wandb_run=None):
        validate_city2bdd_baseline(cfg)
        prototype_path = cfg.SEMISUPNET.ETJC_EXPERT_PROTOTYPES
        if not prototype_path or not os.path.isfile(prototype_path):
            raise FileNotFoundError(
                "strict City->BDD training requires a 20k expert prototype artifact"
            )
        super().__init__(cfg, wandb_run=wandb_run)
        artifact = load_artifact(prototype_path, map_location=torch.device(self.model_teacher.device))
        validate_artifact(
            artifact,
            dataset="BDD_day_train_city2bdd",
            iteration=20000,
            num_classes=cfg.MODEL.ROI_HEADS.NUM_CLASSES,
            prototype_dim=cfg.SEMISUPNET.ETJC_PROTO_DIM,
        )
        self.proto_banks["expert_tgt"] = artifact_bank(
            artifact, torch.device(self.model_teacher.device)
        )
        self.prototype_banks_checkpoint = PrototypeBanksCheckpoint(self.proto_banks)
        self.checkpointer.add_checkpointable(
            "prototype_banks", self.prototype_banks_checkpoint
        )
        self._teacher_initialized = False
        self._allow_teacher_ema = False
        self._last_logged_stage = None

    def resume_or_load(self, resume=True):
        super().resume_or_load(resume=resume)
        self._teacher_initialized = self.start_iter > self.cfg.SEMISUPNET.BURN_UP_STEP

    def _update_teacher_model(self, keep_rate=0.9996):
        if self._allow_teacher_ema:
            super()._update_teacher_model(keep_rate)

    def _initialize_teacher_if_needed(self):
        burn_in = self.cfg.SEMISUPNET.BURN_UP_STEP
        if self.iter >= burn_in and not self._teacher_initialized:
            self._copy_main_model()
            self._teacher_initialized = True

    def _update_teacher_after_student(self):
        if (
            self.iter >= self.cfg.SEMISUPNET.BURN_UP_STEP
            and self._teacher_initialized
            and self.iter % self.cfg.SEMISUPNET.TEACHER_UPDATE_ITER == 0
        ):
            self._allow_teacher_ema = True
            try:
                self._update_teacher_model(self.cfg.SEMISUPNET.EMA_KEEP_RATE)
            finally:
                self._allow_teacher_ema = False

    def _log_stage_boundary(self):
        stage = training_stage(
            self.iter,
            self.cfg.SEMISUPNET.BURN_UP_STEP,
            self.cfg.SEMISUPNET.ETJC_START_ITER,
        )
        if stage is not self._last_logged_stage:
            logging.getLogger(__name__).info(
                "City->BDD stage=%s iter=%d ETCT=%s ETJC=%s",
                stage.value,
                self.iter,
                stage is not TrainingStage.BURN_IN,
                stage is TrainingStage.PROTOTYPE_ALIGNMENT,
            )
            self._last_logged_stage = stage

    def _teacher_and_expert_labels(self, unlabel_strong, unlabel_weak):
        expert_labels = self.dino_instances_for_batch(unlabel_strong, unlabel_weak)
        self.branch = "unsup_data_weak"
        with torch.no_grad():
            _, _, teacher_detections, _ = self.model_teacher(
                unlabel_weak, branch="unsup_data_weak"
            )
        teacher_detections = self.add_teacher_prob_fields(teacher_detections)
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

    def _weight_losses(self, record_dict):
        weighted = {}
        for key, value in record_dict.items():
            if not key.startswith("loss"):
                continue
            if key == "loss_proto_es":
                weight = self.cfg.SEMISUPNET.ETJC_LOSS_WEIGHT_ES
            elif key == "loss_proto_ts":
                weight = self.cfg.SEMISUPNET.ETJC_LOSS_WEIGHT_TS
            elif key == "loss_proto_cd":
                weight = self.cfg.SEMISUPNET.ETJC_LOSS_WEIGHT_CD
            else:
                weight = target_loss_weight(key, self.cfg)
            weighted[key] = value * weight
        return weighted

    def run_step_full_semisup(self):
        self._trainer.iter = self.iter
        assert self.model.training
        self._initialize_teacher_if_needed()
        self._log_stage_boundary()

        start = time.perf_counter()
        label_strong, label_weak, unlabel_strong, unlabel_weak = next(
            self._trainer._data_loader_iter
        )
        data_time = time.perf_counter() - start
        all_source = label_strong + label_weak
        record_dict = {}

        self.branch = "supervised"
        source_losses, _, _, _ = self.model(all_source, branch="supervised")
        record_dict.update(source_losses)

        if self.iter >= self.cfg.SEMISUPNET.BURN_UP_STEP:
            unlabel_strong = self.remove_label(unlabel_strong)
            unlabel_weak = self.remove_label(unlabel_weak)
            collaborative, teacher_detections, expert_labels = self._teacher_and_expert_labels(
                unlabel_strong, unlabel_weak
            )
            target_strong = self.add_label(unlabel_strong, collaborative)

            self.branch = "supervised_target"
            target_losses, _, _, _ = self.model(
                target_strong, branch="supervised_target"
            )
            record_dict.update({key + "_pseudo": value for key, value in target_losses.items()})

            if self.iter >= self.cfg.SEMISUPNET.ETJC_START_ITER:
                record_dict.update(
                    self._etjc_losses(
                        all_source,
                        collaborative,
                        teacher_detections,
                        expert_labels,
                    )
                )

        if self.use_etjc:
            zero_anchor = self._prototype_zero_loss()
            for key in ("loss_proto_es", "loss_proto_ts", "loss_proto_cd"):
                record_dict.setdefault(key, zero_anchor)

        loss_dict = self._weight_losses(record_dict)
        losses = sum(loss_dict.values())
        metrics = dict(record_dict)
        metrics["data_time"] = data_time
        self._write_metrics(metrics)

        self.optimizer.zero_grad()
        losses.backward()
        self.optimizer.step()
        self._update_teacher_after_student()
