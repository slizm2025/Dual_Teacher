from dinoteacher.engine.city2bdd_contract import validate_fusion_only_cfg
from dinoteacher.engine.trainer import DINOTeacherTrainer


class CityToBDDFusionTrainer(DINOTeacherTrainer):
    def __init__(self, cfg, wandb_run=None):
        validate_fusion_only_cfg(cfg)
        if cfg.SEMISUPNET.ETJC_ENABLE:
            raise ValueError("fusion-only training requires SEMISUPNET.ETJC_ENABLE=False")
        if not cfg.SEMISUPNET.USE_COLLABORATIVE_LABELS:
            raise ValueError(
                "fusion-only training requires SEMISUPNET.USE_COLLABORATIVE_LABELS=True"
            )
        super().__init__(cfg, wandb_run=wandb_run)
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
