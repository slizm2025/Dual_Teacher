import os

import torch

from dinoteacher.engine.city2bdd_contract import validate_strict_cfg
from dinoteacher.engine.expert_artifact import (
    PrototypeBanksCheckpoint,
    artifact_bank,
    load_artifact,
    validate_artifact,
)
from dinoteacher.engine.trainer import DINOTeacherTrainer


class ETSCityToBDDTrainer(DINOTeacherTrainer):
    def __init__(self, cfg, wandb_run=None):
        validate_strict_cfg(cfg)
        prototype_path = cfg.SEMISUPNET.ETJC_EXPERT_PROTOTYPES
        if not prototype_path or not os.path.isfile(prototype_path):
            raise FileNotFoundError(
                "strict C->B training requires SEMISUPNET.ETJC_EXPERT_PROTOTYPES"
            )
        super().__init__(cfg, wandb_run=wandb_run)
        artifact = load_artifact(
            prototype_path, map_location=torch.device(self.model_teacher.device)
        )
        validate_artifact(
            artifact,
            dataset="BDD_day_train",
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

    def resume_or_load(self, resume=True):
        super().resume_or_load(resume=resume)
        self._teacher_initialized = self.start_iter > self.cfg.SEMISUPNET.BURN_UP_STEP

    def _update_teacher_model(self, keep_rate=0.9996):
        if self._allow_teacher_ema:
            super()._update_teacher_model(keep_rate)

    def run_step_full_semisup(self):
        burn_in = self.cfg.SEMISUPNET.BURN_UP_STEP
        if self.iter >= burn_in and not self._teacher_initialized:
            self._copy_main_model()
            self._teacher_initialized = True
        super().run_step_full_semisup()
        if (
            self.iter >= burn_in
            and self._teacher_initialized
            and self.iter % self.cfg.SEMISUPNET.TEACHER_UPDATE_ITER == 0
        ):
            self._allow_teacher_ema = True
            try:
                self._update_teacher_model(self.cfg.SEMISUPNET.EMA_KEEP_RATE)
            finally:
                self._allow_teacher_ema = False

    def _etjc_losses(self, source_data, target_instances, teacher_dets, expert_labels):
        if self.iter < self.cfg.SEMISUPNET.ETJC_START_ITER:
            return {}
        return super()._etjc_losses(
            source_data, target_instances, teacher_dets, expert_labels
        )
