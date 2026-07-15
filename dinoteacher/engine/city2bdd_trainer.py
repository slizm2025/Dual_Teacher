"""Single authoritative trainer for the Cityscapes -> BDD100k ETS reproduction.

Flattens the previous Strict/Exact/PaperExact/Closed/Final/Release inheritance
chain into one class. Training schedule (paper Sec. 5.2 / Algorithm 1):

  < 20k       source-only supervised burn-in; teacher parameters untouched
  20k         single hard copy student -> teacher, then ETCT starts
  20k - 25k   source supervised + ETCT collaborative target loss
  >= 25k      previous losses continue + three ETJC prototype losses
  every step  teacher EMA (0.9996) exactly once, after the optimizer step

Teacher only ever sees the weak target view; the student target loss only uses
the strong target view. Total loss follows Eq.(14):
  L_sup + L_colsup + 0.1 L_ES + L_TS + L_CD
(the duplicated L_colsup on Algorithm 1 line 26 is a typesetting error).
"""

import logging
import os
import time

import torch
from detectron2.utils import comm

from dinoteacher.engine.city2bdd_contract import (
    TrainingStage,
    build_contract_report,
    contract_snapshot,
    is_paper_etct,
    target_loss_weight,
    training_stage,
)
from dinoteacher.engine.city2bdd_provenance import validate_sidecar
from dinoteacher.engine.expert_artifact import (
    PrototypeBanksCheckpoint,
    artifact_bank,
    diff_artifact_reference,
    load_artifact,
    validate_artifact_structure,
)
from dinoteacher.engine.trainer import DINOTeacherTrainer


class ETSCityToBDDTrainer(DINOTeacherTrainer):
    def __init__(self, cfg, wandb_run=None):
        logger = logging.getLogger(__name__)
        # Diagnose (never raises): the report labels the mode and lists every
        # deviation from the nearest reference template.
        self.report = build_contract_report(cfg)
        self.contract_mode = self.report.mode
        self.class_profile = self.report.class_profile
        self.strict_provenance = cfg.SEMISUPNET.STRICT_PROVENANCE
        num_classes = cfg.MODEL.ROI_HEADS.NUM_CLASSES

        # ---- structural: batch must divide across the world size ----
        world_size = comm.get_world_size()
        for name in ("IMG_PER_BATCH_LABEL", "IMG_PER_BATCH_UNLABEL"):
            per_batch = getattr(cfg.SOLVER, name)
            if per_batch % world_size != 0:
                raise ValueError(
                    "SOLVER.{}={} is not divisible by the {} training processes; "
                    "pick a GPU count that divides it.".format(name, per_batch, world_size)
                )
        if world_size != 4 and comm.is_main_process():
            logger.warning(
                "City->BDD paper uses 4 GPUs; running on %d. Global batch stays "
                "%d source + %d target (per-GPU load and BN statistics differ).",
                world_size,
                cfg.SOLVER.IMG_PER_BATCH_LABEL,
                cfg.SOLVER.IMG_PER_BATCH_UNLABEL,
            )

        # ---- pseudo-label provenance: sidecar integrity is structural; the
        # recorded iteration/threshold/role are informational. Missing sidecar
        # is an error only under STRICT_PROVENANCE. ----
        payload, errors = validate_sidecar(
            cfg.SEMISUPNET.LABELER_TARGET_PSEUDOGT,
            num_classes=num_classes,
            required=self.strict_provenance,
        )
        if errors:
            raise ValueError("expert pseudo-label provenance: " + "; ".join(errors))
        if payload is None and comm.is_main_process():
            logger.warning(
                "expert pseudo-label sidecar absent; provenance not verified "
                "(STRICT_PROVENANCE=False)."
            )

        etjc_enabled = cfg.SEMISUPNET.ETJC_ENABLE
        if etjc_enabled:
            prototype_path = cfg.SEMISUPNET.ETJC_EXPERT_PROTOTYPES
            # Structural: ETJC cannot run without the prototype artifact file.
            if not prototype_path or not os.path.isfile(prototype_path):
                raise FileNotFoundError(
                    "City->BDD training with ETJC requires SEMISUPNET.ETJC_EXPERT_PROTOTYPES"
                )
            proto_payload, proto_errors = validate_sidecar(
                prototype_path, num_classes=num_classes, required=self.strict_provenance
            )
            if proto_errors:
                raise ValueError("expert prototype provenance: " + "; ".join(proto_errors))
            if proto_payload is None and comm.is_main_process():
                logger.warning(
                    "expert prototype sidecar absent; provenance not verified "
                    "(STRICT_PROVENANCE=False)."
                )

        super().__init__(cfg, wandb_run=wandb_run)

        # ---- structural: registered dataset thing_classes must match NUM_CLASSES
        # (guards custom class counts; silently skips datasets without metadata) ----
        self._check_dataset_class_counts(cfg, num_classes, logger)

        if etjc_enabled:
            artifact = load_artifact(
                prototype_path, map_location=torch.device(self.model_teacher.device)
            )
            # Structural: shapes/dims must match the model or the bank cannot load.
            validate_artifact_structure(
                artifact, num_classes, cfg.SEMISUPNET.ETJC_PROTO_DIM
            )
            # Diagnostic: dataset/iteration/frozen and the recording fields.
            ref_diffs = diff_artifact_reference(
                artifact, dataset=cfg.DATASETS.TRAIN_UNLABEL[0], iteration=20000
            )
            field_diffs = []
            for field, actual, ref in (
                ("momentum", artifact.momentum, cfg.SEMISUPNET.ETJC_PROTO_MOMENTUM),
                ("confidence_threshold", artifact.confidence_threshold, cfg.SEMISUPNET.BBOX_THRESHOLD),
                ("dino_model", artifact.config.dino_model, cfg.SEMISUPNET.DINO_BBONE_MODEL),
            ):
                if actual != ref:
                    field_diffs.append("{}={!r} (ref {!r})".format(field, actual, ref))
            if (ref_diffs or field_diffs) and comm.is_main_process():
                logger.warning(
                    "expert prototype artifact deviates from reference: %s",
                    "; ".join(["{}={!r} (ref {!r})".format(*d) for d in ref_diffs] + field_diffs),
                )
            self.proto_banks["expert_tgt"] = artifact_bank(
                artifact, torch.device(self.model_teacher.device)
            )
            self.prototype_banks_checkpoint = PrototypeBanksCheckpoint(self.proto_banks)
            self.checkpointer.add_checkpointable(
                "prototype_banks", self.prototype_banks_checkpoint
            )

        # ---- pseudo-label content: class-id range and width>num_classes are
        # structural (would crash / cannot be padded); sub-threshold scores are
        # informational (BBOX_THRESHOLD is tunable, the fusion re-thresholds). ----
        below_threshold = 0
        for image_id, record in self.dino_pseudogt.items():
            instances = record["instances_dino"]
            if not len(instances):
                continue
            if int(instances.pred_classes.max()) >= num_classes:
                raise ValueError(
                    "pseudo labels contain a class id >= {} for image {}".format(
                        num_classes, image_id
                    )
                )
            if instances.has("class_probs") and instances.class_probs.shape[1] > num_classes:
                raise ValueError(
                    "pseudo-label probability width {} exceeds NUM_CLASSES {} for image {}".format(
                        instances.class_probs.shape[1], num_classes, image_id
                    )
                )
            below_threshold += int((instances.scores < cfg.SEMISUPNET.BBOX_THRESHOLD).sum())
        if below_threshold and comm.is_main_process():
            logger.warning(
                "%d expert pseudo-label boxes are below BBOX_THRESHOLD=%s (informational).",
                below_threshold,
                cfg.SEMISUPNET.BBOX_THRESHOLD,
            )

        self._teacher_initialized = False
        self._allow_teacher_ema = False
        self._last_logged_stage = None
        if comm.is_main_process():
            text, has_diffs = contract_snapshot(cfg, self.report)
            (logger.warning if has_diffs else logger.info)(text)

    def _check_dataset_class_counts(self, cfg, num_classes, logger):
        """Structural: every registered dataset's thing_classes count must equal
        NUM_CLASSES. Datasets without thing_classes metadata are skipped."""
        from detectron2.data import MetadataCatalog

        names = []
        for key in ("TRAIN_LABEL", "TRAIN_UNLABEL", "TEST"):
            names += list(getattr(cfg.DATASETS, key))
        for name in dict.fromkeys(names):
            things = getattr(MetadataCatalog.get(name), "thing_classes", None)
            if things is not None and len(things) != num_classes:
                raise ValueError(
                    "dataset {!r} has {} thing_classes but NUM_CLASSES={}".format(
                        name, len(things), num_classes
                    )
                )


    def resume_or_load(self, resume=True):
        super().resume_or_load(resume=resume)
        self._teacher_initialized = self.start_iter > self.cfg.SEMISUPNET.BURN_UP_STEP

    def train(self):
        # The paper reports the EMA teacher. The eval hook stores its metrics in
        # _last_eval_results_teacher; the base train() only checks the unset
        # _last_eval_results and would return None, so surface the teacher's.
        self.train_loop(self.start_iter, self.max_iter)
        if hasattr(self, "_last_eval_results_teacher") and comm.is_main_process():
            return self._last_eval_results_teacher
        return None

    # ---- teacher lifecycle: frozen in burn-in, copied once at 20k, ----
    # ---- EMA exactly once per step after the optimizer step         ----

    def _update_teacher_model(self, keep_rate=0.9996):
        # The base trainer calls this at the start of every step; the gate
        # ensures EMA only ever runs from _update_teacher_after_student.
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
                stage is TrainingStage.PROTOTYPE_ALIGNMENT and self.use_etjc,
            )
            self._last_logged_stage = stage

    # ---- pseudo labels: teacher reads the weak view only ----

    def _teacher_and_expert_labels(self, unlabel_strong, unlabel_weak):
        expert_labels = self.dino_instances_for_batch(unlabel_strong, unlabel_weak)
        self.branch = "unsup_data_weak"
        with torch.no_grad():
            _, _, teacher_detections, _ = self.model_teacher(
                unlabel_weak, branch="unsup_data_weak"
            )
        teacher_detections = self.add_teacher_prob_fields(teacher_detections)

        if is_paper_etct(self.cfg):
            # Paper baseline: both sides are thresholded at delta=0.8 before
            # matching (Eq. 5); unilateral teacher boxes stay disabled.
            threshold = self.cfg.SEMISUPNET.BBOX_THRESHOLD
            expert_labels = [inst[inst.scores >= threshold] for inst in expert_labels]
            teacher_detections = [
                inst[inst.scores >= threshold] for inst in teacher_detections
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

    # ---- losses ----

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
            elif key == "loss_D_img_s" or key == "loss_D_img_t":
                # The "DAobj...shortcut" meta-arch always emits a GRL domain loss
                # from the supervised branch; DIS_LOSS_WEIGHT=0 must zero it so no
                # adversarial gradient reaches the backbone (paper uses no
                # image-level domain discriminator).
                weight = self.cfg.SEMISUPNET.DIS_LOSS_WEIGHT
            else:
                weight = target_loss_weight(key, self.cfg)
            weighted[key] = value * weight
        return weighted

    # The cross-domain prototype loss (Eq. 13) is left to the base trainer,
    # which aligns the current batch's student prototypes against the
    # confidence-weighted EMA prototype banks (Eq. 10). An earlier override that
    # replaced the banks with one-shot mini-batch prototypes was removed as less
    # faithful; the exact Eq.(13) formulation stays [NEEDS VERIFICATION].

    # ---- training step ----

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
            record_dict.update(
                {key + "_pseudo": value for key, value in target_losses.items()}
            )

            if self.use_etjc and self.iter >= self.cfg.SEMISUPNET.ETJC_START_ITER:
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
