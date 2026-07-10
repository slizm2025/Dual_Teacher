"""
Based on the trainer.py file from the original Adaptive Teacher codebase.
See file at https://github.com/facebookresearch/adaptive_teacher/blob/main/adapteacher/engine/trainer.py
"""

import os
import time
import logging
import torch
from torch.nn.parallel import DistributedDataParallel
from fvcore.nn.precise_bn import get_bn_modules
import numpy as np
from collections import OrderedDict

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.engine import DefaultTrainer, SimpleTrainer, TrainerBase
from detectron2.engine.train_loop import AMPTrainer
from detectron2.utils.events import EventStorage
from detectron2.evaluation import verify_results, DatasetEvaluators
# from detectron2.evaluation import COCOEvaluator, verify_results, DatasetEvaluators

from detectron2.data.dataset_mapper import DatasetMapper
from detectron2.engine import hooks
from detectron2.structures.boxes import Boxes
from detectron2.structures.instances import Instances
from detectron2.structures import pairwise_iou
from detectron2.data import MetadataCatalog

from adapteacher.data.build import (
    build_detection_semisup_train_loader,
    build_detection_test_loader,
    build_detection_semisup_train_loader_two_crops,
)
from adapteacher.engine.hooks import LossEvalHook
from adapteacher.modeling.meta_arch.ts_ensemble import EnsembleTSModel
from adapteacher.solver.build import build_lr_scheduler
from adapteacher.evaluation import PascalVOCDetectionEvaluator, COCOEvaluator
from dinoteacher.data.dataset_mapper import DatasetMapperTwoCropSeparateKeepTf
from dinoteacher.checkpoint.detection_checkpoint import DetectionTSCheckpointer
from dinoteacher.engine.align_head import TeacherStudentAlignHead
from dinoteacher.engine.build_dino import DinoVitFeatureExtractor
from dinoteacher.engine.collaborative_fusion import (
    build_collaborative_pseudo_labels,
    fill_unassessed_quality,
    pad_class_probs,
)
from dinoteacher.engine.prototype_align import (
    PrototypeNetwork,
    PrototypeBank,
    batch_class_prototypes,
    prototype_alignment_loss,
)

from adapteacher.engine.probe import OpenMatchTrainerProbe
import copy
import pickle

# DINO Teacher model initialization and trainer. Based on ATeacherTrainer from Adaptive Teacher
class DINOTeacherTrainer(DefaultTrainer):
    def __init__(self, cfg, wandb_run=None):
        """
        Args:
            cfg (CfgNode):
            wandb_run (wandb.run): wandb run for logging
        """
        cfg = DefaultTrainer.auto_scale_workers(cfg, comm.get_world_size())
        expert_pseudo_path = cfg.SEMISUPNET.LABELER_TARGET_PSEUDOGT
        if cfg.SEMISUPNET.USE_COLLABORATIVE_LABELS:
            if not isinstance(expert_pseudo_path, str) or not expert_pseudo_path:
                raise ValueError(
                    "USE_COLLABORATIVE_LABELS requires LABELER_TARGET_PSEUDOGT "
                    "to point to generated expert pseudo labels."
                )
            if not os.path.isfile(expert_pseudo_path):
                raise FileNotFoundError(expert_pseudo_path)
        data_loader = self.build_train_loader(cfg)

        # create an student model
        model = self.build_model(cfg)

        # ETJC (paper Sec. 4.3): attach the student prototype network before the
        # optimizer is built so its parameters are actually trained.
        self.use_etjc = cfg.SEMISUPNET.ETJC_ENABLE
        if self.use_etjc:
            proto_in_dim = model.roi_heads.box_head.output_shape.channels
            model.prototype_head = PrototypeNetwork(
                proto_in_dim,
                cfg.SEMISUPNET.ETJC_PROTO_HIDDEN_DIM,
                cfg.SEMISUPNET.ETJC_PROTO_DIM,
            ).to(torch.device(model.device))

        optimizer = self.build_optimizer(cfg, model)

        # Adaptive Teacher specific domain invariance
        self.use_adversarial_invariance = cfg.SEMISUPNET.DIS_LOSS_WEIGHT > 0
        self.branch = 'supervised'
        if cfg.SEMISUPNET.USE_FEATURE_ALIGN:
            # If DINO alignment is used, add the model
            self.align_layer = cfg.SEMISUPNET.FEATURE_ALIGN_LAYER
            self.use_feature_align = True
            self.student_align_feat = {}
            student_align_dim = model.backbone._out_feature_channels[cfg.SEMISUPNET.FEATURE_ALIGN_LAYER]
            model.align_teacher = DinoVitFeatureExtractor(cfg, model_name=cfg.SEMISUPNET.ALIGN_MODEL, normalize_feature=cfg.SEMISUPNET.ALIGN_HEAD_NORMALIZE).eval()
            teacher_align_dim = [*model.align_teacher.modules()][-2].normalized_shape[0]
            model.align_student_head = TeacherStudentAlignHead(cfg, student_align_dim, teacher_align_dim, normalize_feature=model.align_teacher.normalize_feature)
            self._register_input_hook_feat_align(model, 'proposal_generator')

            model.align_teacher = model.align_teacher.to((torch.device(model.device)))
            model.align_student_head = model.align_student_head.to((torch.device(model.device)))   
            # self.align_easy_augs_only = cfg.SEMISUPNET.ALIGN_EASY_ONLY
            # self.align_target_iter = cfg.SEMISUPNET.FEATURE_ALIGN_TARGET_START
        else:
            self.use_feature_align = False


        if type(cfg.SEMISUPNET.LABELER_TARGET_PSEUDOGT) == str:
            file_in = cfg.SEMISUPNET.LABELER_TARGET_PSEUDOGT
            self.use_dino_PL = True
            with open(file_in, 'rb') as f_in:
                temp_dict = pickle.load(f_in)
            self.dino_pseudogt = {}
            for img in temp_dict:
                self.dino_pseudogt[img['image_id']] = img
        else:
            self.use_dino_PL = False

        if type(cfg.SEMISUPNET.LABELER_PSEUDOGT_SWAP) == str:
            assert type(cfg.SEMISUPNET.LABELER_PSEUDOGT_SWAP_ITER) == int
            self.PL_swap = cfg.SEMISUPNET.LABELER_PSEUDOGT_SWAP
            self.PL_swap_iter = cfg.SEMISUPNET.LABELER_PSEUDOGT_SWAP_ITER
        else:
            self.PL_swap = None

        # create an teacher model
        model_teacher = self.build_model(cfg)
        self.model_teacher = model_teacher

        if self.use_etjc:
            # Teacher prototype network is the EMA copy of the student's: it is
            # part of the model state dict, so _update_teacher_model handles it.
            model_teacher.prototype_head = PrototypeNetwork(
                proto_in_dim,
                cfg.SEMISUPNET.ETJC_PROTO_HIDDEN_DIM,
                cfg.SEMISUPNET.ETJC_PROTO_DIM,
            ).to(torch.device(model_teacher.device))
            num_classes = cfg.MODEL.ROI_HEADS.NUM_CLASSES
            proto_dim = cfg.SEMISUPNET.ETJC_PROTO_DIM
            proto_mom = cfg.SEMISUPNET.ETJC_PROTO_MOMENTUM
            device = torch.device(model.device)
            # EMA prototype banks (Eq. 10). Not stored on the models: the
            # student->teacher EMA weight copy must not overwrite them. They are
            # re-warmed after a checkpoint resume.
            self.proto_banks = {
                "expert_tgt": PrototypeBank(num_classes, proto_dim, proto_mom, device),
                "teacher_tgt": PrototypeBank(num_classes, proto_dim, proto_mom, device),
                "student_tgt": PrototypeBank(num_classes, proto_dim, proto_mom, device),
                "student_src": PrototypeBank(num_classes, proto_dim, proto_mom, device),
            }
            if cfg.SEMISUPNET.ETJC_EXPERT_PROTOTYPES:
                state = torch.load(cfg.SEMISUPNET.ETJC_EXPERT_PROTOTYPES, map_location=device)
                self.proto_banks["expert_tgt"].load_state_dict(state)
                self.proto_banks["expert_tgt"].freeze()
            # Backbone features captured per branch to pool prototype ROI features
            # without an extra backbone pass (same pattern as the align head).
            self._proto_feats = {}
            self.model_student_ref = model  # unwrapped student, valid under DDP
            self._register_input_hook_prototypes(model, 'proposal_generator')
            self._register_input_hook_prototypes(model_teacher, 'proposal_generator')

        # For training, wrap with DDP. But don't need this for inference.
        if comm.get_world_size() > 1:
            model = DistributedDataParallel(
                model, device_ids=[comm.get_local_rank()], broadcast_buffers=False
            )
            if self.use_feature_align:
                model.align_teacher = model.module.align_teacher
                model.align_student_head = model.module.align_student_head
                model.forward_backbone = model.module.forward_backbone


        TrainerBase.__init__(self)
        self._trainer = (AMPTrainer if cfg.SOLVER.AMP.ENABLED else SimpleTrainer)(
            model, data_loader, optimizer
        )
        self.scheduler = self.build_lr_scheduler(cfg, optimizer)
        # self.model.align_teacher.eval()

        # Ensemble teacher and student model is for model saving and loading
        ensem_ts_model = EnsembleTSModel(model_teacher, model)

        self.checkpointer = DetectionTSCheckpointer(
            ensem_ts_model,
            cfg.OUTPUT_DIR,
            optimizer=optimizer,
            scheduler=self.scheduler,
        )
        self.start_iter = 0
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.cfg = cfg

        self.probe = OpenMatchTrainerProbe(cfg)
        self.register_hooks(self.build_hooks())

        # if wandb_run is not None:
        #     self.log_wandb = True
        #     self.wandb_run = wandb_run
        # else:
        #     self.log_wandb = False

    def resume_or_load(self, resume=True):
        """
        If `resume==True` and `cfg.OUTPUT_DIR` contains the last checkpoint (defined by
        a `last_checkpoint` file), resume from the file. Resuming means loading all
        available states (eg. optimizer and scheduler) and update iteration counter
        from the checkpoint. ``cfg.MODEL.WEIGHTS`` will not be used.
        Otherwise, this is considered as an independent training. The method will load model
        weights from the file `cfg.MODEL.WEIGHTS` (but will not load other states) and start
        from iteration 0.
        Args:
            resume (bool): whether to do resume or not
        """
        print('\n\n\n\n',self.cfg.MODEL.WEIGHTS,'\n\n\n\n')
        checkpoint = self.checkpointer.resume_or_load(
            self.cfg.MODEL.WEIGHTS, resume=resume
        )
        if resume and self.checkpointer.has_checkpoint():
            self.start_iter = checkpoint.get("iteration", -1) + 1
            # The checkpoint stores the training iteration that just finished, thus we start
            # at the next iteration (or iter zero if there's no checkpoint).
        if isinstance(self.model, DistributedDataParallel):
            # broadcast loaded data/model from the first rank, because other
            # machines may not have access to the checkpoint file
            self.start_iter = comm.all_gather(self.start_iter)[0]

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_list = []
        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type

        if evaluator_type == "coco":
            evaluator_list.append(COCOEvaluator(
                dataset_name, output_dir=output_folder))
        elif evaluator_type == "pascal_voc":
            return PascalVOCDetectionEvaluator(dataset_name)
        elif evaluator_type == "pascal_voc_water":
            return PascalVOCDetectionEvaluator(dataset_name, target_classnames=["bicycle", "bird", "car", "cat", "dog", "person"])
        if len(evaluator_list) == 0:
            raise NotImplementedError(
                "no Evaluator for the dataset {} with the type {}".format(
                    dataset_name, evaluator_type
                )
            )
        elif len(evaluator_list) == 1:
            return evaluator_list[0]

        return DatasetEvaluators(evaluator_list)

    @classmethod
    def build_train_loader(cls, cfg):
        mapper = DatasetMapperTwoCropSeparateKeepTf(cfg, is_train=True, keep_tf_data=True)
        return build_detection_semisup_train_loader_two_crops(cfg, mapper)

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        return build_lr_scheduler(cfg, optimizer)

    def train(self):
        self.train_loop(self.start_iter, self.max_iter)
        if hasattr(self, "_last_eval_results") and comm.is_main_process():
            verify_results(self.cfg, self._last_eval_results)
            return self._last_eval_results

    def train_loop(self, start_iter: int, max_iter: int):
        logger = logging.getLogger(__name__)
        logger.info("Starting training from iteration {}".format(start_iter))

        self.iter = self.start_iter = start_iter
        self.max_iter = max_iter

        with EventStorage(start_iter) as self.storage:
            try:
                self.before_train()

                for self.iter in range(start_iter, max_iter):
                    self.before_step()
                    self.run_step_full_semisup()
                    self.after_step()
            except Exception:
                logger.exception("Exception during training:")
                raise
            finally:
                self.after_train()

    # Pseudo-Label Selection
    def threshold_bbox(self, proposal_bbox_inst, thres=0.7, proposal_type="roih"):
        if proposal_type == "rpn":
            valid_map = proposal_bbox_inst.objectness_logits > thres

            # create instances containing boxes and gt_classes
            image_shape = proposal_bbox_inst.image_size
            new_proposal_inst = Instances(image_shape)

            # create box
            new_bbox_loc = proposal_bbox_inst.proposal_boxes.tensor[valid_map, :]
            new_boxes = Boxes(new_bbox_loc)

            # add boxes to instances
            new_proposal_inst.gt_boxes = new_boxes
            new_proposal_inst.objectness_logits = proposal_bbox_inst.objectness_logits[
                valid_map
            ]
        elif proposal_type == "roih":
            valid_map = proposal_bbox_inst.scores > thres

            # create instances containing boxes and gt_classes
            image_shape = proposal_bbox_inst.image_size
            new_proposal_inst = Instances(image_shape)

            # create box
            new_bbox_loc = proposal_bbox_inst.pred_boxes.tensor[valid_map, :]
            new_boxes = Boxes(new_bbox_loc)

            # add boxes to instances
            new_proposal_inst.gt_boxes = new_boxes
            new_proposal_inst.gt_classes = proposal_bbox_inst.pred_classes[valid_map]
            new_proposal_inst.scores = proposal_bbox_inst.scores[valid_map]

        elif proposal_type == "dino":
            valid_map = proposal_bbox_inst.gt_scores > thres
            new_proposal_inst = proposal_bbox_inst[valid_map]

        return new_proposal_inst

    def process_pseudo_label(
        self, proposals_rpn_unsup_k, cur_threshold, proposal_type, pseudo_label_method=""
    ):
        list_instances = []
        num_proposal_output = 0.0
        for proposal_bbox_inst in proposals_rpn_unsup_k:
            # thresholding
            if pseudo_label_method == "thresholding":
                proposal_bbox_inst = self.threshold_bbox(
                    proposal_bbox_inst, thres=cur_threshold, proposal_type=proposal_type
                )
            else:
                raise ValueError("Unkown pseudo label boxes methods")
            num_proposal_output += len(proposal_bbox_inst)
            list_instances.append(proposal_bbox_inst)
        num_proposal_output = num_proposal_output / len(proposals_rpn_unsup_k)
        return list_instances, num_proposal_output

    def dino_instances_for_batch(self, unlabel_data_q, unlabel_data_k):
        instances = [
            self.dino_pseudogt[x["image_id"]]["instances_dino"]
            for x in unlabel_data_q
        ]
        boxes = [
            (x["tf_data"].apply_box(y.pred_boxes), y.scores, y.pred_classes, y)
            for x, y in zip(unlabel_data_q, instances)
        ]
        try:
            device = next(self.model_teacher.parameters()).device
        except StopIteration:
            device = torch.device(self.model_teacher.device)
        num_classes = self.cfg.MODEL.ROI_HEADS.NUM_CLASSES
        dino_pseudo_labels = []
        for i in range(len(instances)):
            new_instances = Instances(unlabel_data_k[i]["image"].shape[-2:])
            pred_boxes = torch.as_tensor(
                boxes[i][0], dtype=torch.float32, device=device
            )
            new_instances.pred_boxes = Boxes(pred_boxes)
            new_instances.scores = boxes[i][1].to(device)
            new_instances.pred_classes = boxes[i][2].to(device)
            source_inst = boxes[i][3]
            if source_inst.has("class_probs"):
                new_instances.class_probs = pad_class_probs(
                    source_inst.class_probs.to(device), num_classes
                )
            else:
                probs = new_instances.scores.new_zeros(
                    (len(new_instances), num_classes)
                )
                if len(new_instances):
                    probs[
                        torch.arange(len(new_instances), device=device),
                        new_instances.pred_classes,
                    ] = new_instances.scores
                new_instances.class_probs = probs
            if source_inst.has("box_quality"):
                new_instances.box_quality = source_inst.box_quality.to(device)
            else:
                new_instances.box_quality = torch.ones_like(new_instances.scores)
            dino_pseudo_labels.append(new_instances)
        return dino_pseudo_labels

    def add_teacher_prob_fields(self, teacher_instances):
        num_classes = self.cfg.MODEL.ROI_HEADS.NUM_CLASSES
        enriched = []
        for inst in teacher_instances:
            if not inst.has("class_probs"):
                probs = inst.scores.new_zeros((len(inst), num_classes))
                if len(inst):
                    probs[torch.arange(len(inst), device=probs.device), inst.pred_classes] = inst.scores
                inst.class_probs = probs
            else:
                inst.class_probs = pad_class_probs(inst.class_probs, num_classes)
            if not inst.has("box_quality"):
                inst.box_quality = torch.ones_like(inst.scores)
            enriched.append(inst)
        return enriched

    def collaborative_pseudo_labels(self, expert_instances, teacher_instances, cur_threshold):
        labels = []
        for expert_inst, teacher_inst in zip(expert_instances, teacher_instances):
            labels.append(
                build_collaborative_pseudo_labels(
                    expert_inst,
                    teacher_inst,
                    iou_threshold=self.cfg.SEMISUPNET.COLLAB_MATCH_IOU,
                    base_threshold=cur_threshold,
                    teacher_unilateral_threshold=self.cfg.SEMISUPNET.COLLAB_TEACHER_UNILATERAL_THRESHOLD,
                    alpha=self.cfg.SEMISUPNET.COLLAB_FUSION_ALPHA,
                    beta=self.cfg.SEMISUPNET.COLLAB_FUSION_BETA,
                    soft_inconsistent=self.cfg.SEMISUPNET.COLLAB_SOFT_INCONSISTENT,
                    class_mode=self.cfg.SEMISUPNET.COLLAB_CLASS_MODE,
                    class_discrepancy_eps=self.cfg.SEMISUPNET.COLLAB_CLASS_DISCREPANCY_EPS,
                    num_classes=self.cfg.MODEL.ROI_HEADS.NUM_CLASSES,
                    matched_score_threshold=self.cfg.SEMISUPNET.COLLAB_MATCHED_SCORE_THRESHOLD,
                )
            )
        num_pseudo = sum(len(x) for x in labels) / max(len(labels), 1)
        return labels, num_pseudo

    def _jitter_boxes(self, boxes, image_shape):
        num_jitter = self.cfg.SEMISUPNET.COLLAB_JITTER_NUM
        pos_sigma = self.cfg.SEMISUPNET.COLLAB_JITTER_POS_SIGMA
        scale_sigma = self.cfg.SEMISUPNET.COLLAB_JITTER_SCALE_SIGMA
        widths = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0)
        heights = (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
        centers_x = (boxes[:, 0] + boxes[:, 2]) * 0.5
        centers_y = (boxes[:, 1] + boxes[:, 3]) * 0.5
        repeated_boxes = boxes.repeat_interleave(num_jitter, dim=0)
        repeated_w = widths.repeat_interleave(num_jitter)
        repeated_h = heights.repeat_interleave(num_jitter)
        repeated_cx = centers_x.repeat_interleave(num_jitter)
        repeated_cy = centers_y.repeat_interleave(num_jitter)

        dx = torch.randn_like(repeated_cx) * pos_sigma * repeated_w
        dy = torch.randn_like(repeated_cy) * pos_sigma * repeated_h
        dw = torch.randn_like(repeated_w) * scale_sigma
        dh = torch.randn_like(repeated_h) * scale_sigma
        jitter_w = (repeated_w * torch.exp(dw)).clamp(min=1.0)
        jitter_h = (repeated_h * torch.exp(dh)).clamp(min=1.0)
        jitter_cx = repeated_cx + dx
        jitter_cy = repeated_cy + dy
        jittered = torch.stack(
            [
                jitter_cx - jitter_w * 0.5,
                jitter_cy - jitter_h * 0.5,
                jitter_cx + jitter_w * 0.5,
                jitter_cy + jitter_h * 0.5,
            ],
            dim=1,
        )
        height, width = image_shape
        jittered[:, 0::2].clamp_(min=0, max=width)
        jittered[:, 1::2].clamp_(min=0, max=height)
        return jittered

    @torch.no_grad()
    def estimate_jitter_quality(self, model, batched_inputs, instances_list):
        """
        Estimate localization quality for each detection by jittering its box,
        refining the jittered boxes with the ROI head, and averaging the IoU
        between the refined boxes and the original one. Runs the box predictor
        directly (no NMS / score filtering) so outputs stay aligned one-to-one
        with the jittered inputs.
        """
        num_jitter = self.cfg.SEMISUPNET.COLLAB_JITTER_NUM
        topk_cfg = self.cfg.SEMISUPNET.COLLAB_JITTER_TOPK
        if num_jitter <= 0:
            raise ValueError("COLLAB_JITTER_NUM must be positive")
        if topk_cfg <= 0:
            raise ValueError("COLLAB_JITTER_TOPK must be positive")
        for inst in instances_list:
            inst.box_quality = torch.zeros_like(inst.scores)
        if not any(len(inst) for inst in instances_list):
            return instances_list

        images = model.preprocess_image(batched_inputs)
        features = model.backbone(images.tensor)
        roi = model.roi_heads
        feats = [features[f] for f in roi.box_in_features]

        jittered_boxes = []
        selected_idx = []
        for inst in instances_list:
            topk = min(topk_cfg, len(inst))
            sel = torch.argsort(inst.scores, descending=True)[:topk]
            selected_idx.append(sel)
            if topk:
                jittered = self._jitter_boxes(inst.pred_boxes.tensor[sel], inst.image_size)
            else:
                jittered = inst.pred_boxes.tensor.new_zeros((0, 4))
            jittered_boxes.append(Boxes(jittered))

        box_feats = roi.box_pooler(feats, jittered_boxes)
        box_feats = roi.box_head(box_feats)
        _, proposal_deltas = roi.box_predictor(box_feats)
        all_jittered = torch.cat([b.tensor for b in jittered_boxes], dim=0)
        # (R, K*4) for class-specific regression, (R, 4) for class-agnostic
        refined_all = roi.box_predictor.box2box_transform.apply_deltas(
            proposal_deltas, all_jittered)

        offset = 0
        for inst, sel in zip(instances_list, selected_idx):
            topk = len(sel)
            if topk == 0:
                continue
            n = topk * num_jitter
            refined = refined_all[offset:offset + n]
            offset += n
            if refined.shape[1] > 4:
                cls = inst.pred_classes[sel].repeat_interleave(num_jitter)
                cols = 4 * cls.unsqueeze(1) + torch.arange(4, device=cls.device).unsqueeze(0)
                refined = refined.gather(1, cols)
            original = inst.pred_boxes.tensor[sel].repeat_interleave(num_jitter, dim=0)
            ious = pairwise_iou(Boxes(original), Boxes(refined)).diag()
            ious = ious.view(topk, num_jitter).mean(dim=1)
            inst.box_quality[sel] = ious.clamp(min=0.05, max=1.0)
            inst.box_quality = fill_unassessed_quality(inst.box_quality, sel)
        return instances_list

    def remove_label(self, label_data):
        for label_datum in label_data:
            if "instances" in label_datum.keys():
                del label_datum["instances"]
        return label_data

    def add_label(self, unlabled_data, label):
        for unlabel_datum, lab_inst in zip(unlabled_data, label):
            unlabel_datum["instances"] = lab_inst
        return unlabled_data
    
    def get_label(self, label_data):
        label_list = []
        for label_datum in label_data:
            if "instances" in label_datum.keys():
                label_list.append(copy.deepcopy(label_datum["instances"]))
        
        return label_list
    
    # Training loop
    def run_step_full_semisup(self):
        self._trainer.iter = self.iter
        assert self.model.training, "Model in eval mode while training, set it to train mode!"
        start = time.perf_counter()
        data = next(self._trainer._data_loader_iter)
        # data_q and data_k from different augmentations (q:strong, k:weak)
        # label_strong, label_weak, unlabed_strong, unlabled_weak
        label_data_q, label_data_k, unlabel_data_q, unlabel_data_k = data
        data_time = time.perf_counter() - start

        # We instantiate and update the EMA model from initialization
        if self.iter % self.cfg.SEMISUPNET.TEACHER_UPDATE_ITER == 0:
            self._update_teacher_model(
                keep_rate=self.cfg.SEMISUPNET.EMA_KEEP_RATE)

        # 3 stages: 
        #   1. source-only supervised training + source-only alignment with DINO
        #   2. source-only supervised training + source and target alignment with DINO
        #   3. supervised training with source gt and target pseudo labels + alignment

        record_dict = {}
        # burn-in stage (supervised training with labeled data)
        if self.iter < self.cfg.SEMISUPNET.BURN_UP_STEP:
            # input both strong and weak supervised data into model
            all_label_data = label_data_q + label_data_k
            all_unlabel_data = unlabel_data_q + unlabel_data_k
            self.branch = "supervised"
            record_dict, _, _, _ = self.model(
                all_label_data, branch="supervised")

            has_target_backbone_feats = 0                

        else:
            #  Remove unlabeled data labels
            unlabel_data_q = self.remove_label(unlabel_data_q)
            unlabel_data_k = self.remove_label(unlabel_data_k)

            cur_threshold = self.cfg.SEMISUPNET.BBOX_THRESHOLD

            # Tracked for ETJC prototype updates
            proposals_roih_unsup_k = None
            dino_pseudo_labels = None

            # Check if labeller pseudo-labels are used
            use_DT_labels = False
            if self.use_dino_PL:
                use_DT_labels = True
                if self.PL_swap == 'full':
                    if self.iter > self.PL_swap_iter:
                        use_DT_labels = False
                elif self.PL_swap == 'half':
                    if self.iter > self.PL_swap_iter and self.iter % 2:
                        use_DT_labels = False

            if use_DT_labels:
                # Use VFM labeller pseudo-labels
                dino_pseudo_labels = self.dino_instances_for_batch(unlabel_data_q, unlabel_data_k)
                
                joint_proposal_dict = {}
                if self.cfg.SEMISUPNET.USE_COLLABORATIVE_LABELS:
                    self.branch = "unsup_data_weak"
                    with torch.no_grad():
                        (
                            _,
                            _,
                            proposals_roih_unsup_k,
                            _,
                        ) = self.model_teacher(unlabel_data_k, branch="unsup_data_weak")
                    proposals_roih_unsup_k = self.add_teacher_prob_fields(proposals_roih_unsup_k)
                    if self.cfg.SEMISUPNET.COLLAB_JITTER_QUALITY:
                        # Quality-aware fusion: estimate localization quality for
                        # BOTH teachers' boxes with the same jitter-refinement
                        # estimator so the score^alpha * quality^beta fusion
                        # weights are comparable across the two sides.
                        proposals_roih_unsup_k = self.estimate_jitter_quality(
                            self.model_teacher, unlabel_data_k, proposals_roih_unsup_k)
                        dino_pseudo_labels = self.estimate_jitter_quality(
                            self.model_teacher, unlabel_data_k, dino_pseudo_labels)
                    pseudo_proposals_dino, num_pseudo_bbox_roih = self.collaborative_pseudo_labels(
                        dino_pseudo_labels, proposals_roih_unsup_k, cur_threshold)
                else:
                    for inst in dino_pseudo_labels:
                        inst.gt_boxes = inst.pred_boxes
                        inst.gt_scores = inst.scores
                        inst.gt_classes = inst.pred_classes
                        inst.gt_quality = inst.box_quality
                    pseudo_proposals_dino, num_pseudo_bbox_roih = self.process_pseudo_label(
                        dino_pseudo_labels, cur_threshold, "dino", "thresholding")
                joint_proposal_dict["proposals_pseudo_roih"] = pseudo_proposals_dino

                if self.use_etjc and proposals_roih_unsup_k is None:
                    # ETJC still needs teacher detections for prototype updates
                    # even when teacher labels are not used for supervision.
                    self.branch = "unsup_data_weak"
                    with torch.no_grad():
                        (
                            _,
                            _,
                            proposals_roih_unsup_k,
                            _,
                        ) = self.model_teacher(unlabel_data_k, branch="unsup_data_weak")

            else:
                # Generate the pseudo-labels using Mean Teacher EMA model
                self.branch = "unsup_data_weak"
                with torch.no_grad():
                    (
                        _,
                        proposals_rpn_unsup_k,
                        proposals_roih_unsup_k,
                        _,
                    ) = self.model_teacher(unlabel_data_k, branch="unsup_data_weak")

                #  Select pseudo-labels
                joint_proposal_dict = {}

                # Pseudo_labeling with RPN head (bbox location/objectness)
                # joint_proposal_dict["proposals_rpn"] = proposals_rpn_unsup_k
                # #Process pseudo labels and thresholding
                # pseudo_proposals_rpn_unsup_k, num_pseudo_bbox_rpn, = self.process_pseudo_label(
                #     proposals_rpn_unsup_k, cur_threshold, "rpn", "thresholding")
                # joint_proposal_dict["proposals_pseudo_rpn"] = pseudo_proposals_rpn_unsup_k

                # Pseudo_labeling for ROI head (bbox location/objectness)
                pseudo_proposals_roih_unsup_k, num_pseudo_bbox_roih = self.process_pseudo_label(
                    proposals_roih_unsup_k, cur_threshold, "roih", "thresholding")
                joint_proposal_dict["proposals_pseudo_roih"] = pseudo_proposals_roih_unsup_k

            # Add pseudo-labels and define datasets
            all_label_data = label_data_q + label_data_k
            unlabel_data_q = self.add_label(
                unlabel_data_q, joint_proposal_dict["proposals_pseudo_roih"])
            if use_DT_labels:
                unlabel_data_k = self.add_label(
                    unlabel_data_k, joint_proposal_dict["proposals_pseudo_roih"])
                all_unlabel_data = unlabel_data_q + unlabel_data_k
            else:
                all_unlabel_data = unlabel_data_q

            # Input both strongly and weakly augmented labeled data into student model
            self.branch = "supervised"
            record_all_label_data, _, _, _ = self.model(
                all_label_data, branch="supervised")
            record_dict.update(record_all_label_data)

            # Input unlabeled data into model (if VFM labels, use both weak and strong)
            self.branch = "supervised_target"
            record_all_unlabel_data, _, _, _ = self.model(
                all_unlabel_data, branch="supervised_target")
            new_record_all_unlabel_data = {}
            for key in record_all_unlabel_data.keys():
                new_record_all_unlabel_data[key + "_pseudo"] = \
                    record_all_unlabel_data[key]
            record_dict.update(new_record_all_unlabel_data)

            # Target image backbone features available for all (2) or hard (1) images
            if use_DT_labels:
                has_target_backbone_feats = 2
            else:
                has_target_backbone_feats = 1

            if self.use_adversarial_invariance:
                # Input weakly labeled data (source) and weakly unlabeled data (target) to student model
                # give sign to the target data
                for i_index in range(len(unlabel_data_k)):
                    # unlabel_data_item = {}
                    for k, v in unlabel_data_k[i_index].items():
                        # label_data_k[i_index][k + "_unlabeled"] = v
                        label_data_k[i_index][k + "_unlabeled"] = v
                    # unlabel_data_k[i_index] = unlabel_data_item

                all_domain_data = label_data_k
                # all_domain_data = label_data_k + unlabel_data_k
                self.branch = "domain"
                record_all_domain_data, _, _, _ = self.model(
                    all_domain_data, branch="domain")
                record_dict.update(record_all_domain_data)
        
        # Feature aligment with teacher model
        if self.use_feature_align:
            # Source images
            if self.cfg.SEMISUPNET.ALIGN_EASY_ONLY:
                # use only weakly augmented images for the alignment target
                easy_feat = self.model.align_teacher(label_data_k)
                teacher_feat = easy_feat.repeat(2,1,1,1)
            else:
                teacher_feat = self.model.align_teacher(all_label_data)
            student_feat = self.model.align_student_head(
                self.student_align_feat['supervised'], teacher_feat.shape[2:])
            align_loss = self.model.align_student_head.align_loss(student_feat, teacher_feat)
            record_dict['loss_align'] = align_loss

            if self.iter >= self.cfg.SEMISUPNET.FEATURE_ALIGN_TARGET_START:
                # has_target_backbone_feats == 0: No target images parsed
                # has_target_backbone_feats == 1: Only strong target images to student model
                # has_target_backbone_feats == 2: All target images to student model

                if self.cfg.SEMISUPNET.ALIGN_EASY_ONLY:
                    # use only weakly augmented images for the alignment target
                    easy_feat_target = self.model.align_teacher(unlabel_data_k)
                    if has_target_backbone_feats == 0 or has_target_backbone_feats == 2:
                        teacher_feat_target = easy_feat_target.repeat(2,1,1,1)
                    else:
                        teacher_feat_target = easy_feat_target
                else:
                    teacher_feat_target = self.model.align_teacher(all_unlabel_data)

                if has_target_backbone_feats == 0:
                    all_unlabel_data = unlabel_data_q + unlabel_data_k
                    backbone_feat_target = self.model.forward_backbone(all_unlabel_data)[self.cfg.SEMISUPNET.FEATURE_ALIGN_LAYER] 
                    student_feat_target = self.model.align_student_head(
                        backbone_feat_target, teacher_feat_target.shape[2:])
                else:
                    student_feat_target = self.model.align_student_head(
                        self.student_align_feat['supervised_target'], teacher_feat_target.shape[2:])
                align_loss_target = self.model.align_student_head.align_loss(
                    student_feat_target, teacher_feat_target)
                record_dict['loss_align_target'] = align_loss_target

        # ETJC: expert/teacher/cross-domain prototype alignment (paper Sec. 4.3)
        if self.use_etjc:
            if self.iter >= self.cfg.SEMISUPNET.BURN_UP_STEP:
                target_instances = joint_proposal_dict["proposals_pseudo_roih"]
                if use_DT_labels:
                    # 'supervised_target' batch is unlabel_data_q + unlabel_data_k,
                    # both carrying the same pseudo labels.
                    target_instances = target_instances + target_instances
                proto_losses = self._etjc_losses(
                    all_label_data, target_instances, proposals_roih_unsup_k, dino_pseudo_labels)
                record_dict.update(proto_losses)
            # Keep every prototype-head parameter in the graph on all ranks so
            # DDP gradient sync stays consistent even when a loss is skipped
            # (burn-in, empty batches, or no overlapping valid classes).
            zero_anchor = self._prototype_zero_loss()
            for key in ("loss_proto_es", "loss_proto_ts", "loss_proto_cd"):
                record_dict.setdefault(key, zero_anchor)


        # weight losses
        loss_dict = {}
        for key in record_dict.keys():
            if key.startswith("loss"):
                if key == "loss_rpn_loc_pseudo" or key == "loss_box_reg_pseudo":
                    # pseudo bbox regression <- 0
                    loss_dict[key] = record_dict[key] * 0
                elif key[-6:] == "pseudo":  # unsupervised loss
                    loss_dict[key] = (
                        record_dict[key] *
                        self.cfg.SEMISUPNET.UNSUP_LOSS_WEIGHT
                    )
                elif (
                    key == "loss_D_img_s" or key == "loss_D_img_t"
                ):  # set weight for discriminator
                    # import pdb
                    # pdb.set_trace()
                    loss_dict[key] = record_dict[key] * self.cfg.SEMISUPNET.DIS_LOSS_WEIGHT
                elif key == "loss_align":
                    loss_dict[key] = record_dict[key] * self.cfg.SEMISUPNET.FEATURE_ALIGN_LOSS_WEIGHT
                elif key == "loss_align_target":
                    loss_dict[key] = record_dict[key] * self.cfg.SEMISUPNET.FEATURE_ALIGN_LOSS_WEIGHT_TARGET
                elif key == "loss_proto_es":
                    loss_dict[key] = record_dict[key] * self.cfg.SEMISUPNET.ETJC_LOSS_WEIGHT_ES
                elif key == "loss_proto_ts":
                    loss_dict[key] = record_dict[key] * self.cfg.SEMISUPNET.ETJC_LOSS_WEIGHT_TS
                elif key == "loss_proto_cd":
                    loss_dict[key] = record_dict[key] * self.cfg.SEMISUPNET.ETJC_LOSS_WEIGHT_CD
                else:  # supervised loss
                    loss_dict[key] = record_dict[key] * 1

        losses = sum(loss_dict.values())

        metrics_dict = record_dict
        metrics_dict["data_time"] = data_time
        self._write_metrics(metrics_dict)

        self.optimizer.zero_grad()
        losses.backward()
        self.optimizer.step()


    def _write_metrics(self, metrics_dict: dict):
        metrics_dict = {
            k: v.detach().cpu().item() if isinstance(v, torch.Tensor) else float(v)
            for k, v in metrics_dict.items()
        }

        # gather metrics among all workers for logging
        # This assumes we do DDP-style training, which is currently the only
        # supported method in detectron2.
        all_metrics_dict = comm.gather(metrics_dict)
        # all_hg_dict = comm.gather(hg_dict)

        if comm.is_main_process():
            if "data_time" in all_metrics_dict[0]:
                # data_time among workers can have high variance. The actual latency
                # caused by data_time is the maximum among workers.
                data_time = np.max([x.pop("data_time")
                                   for x in all_metrics_dict])
                self.storage.put_scalar("data_time", data_time)

            # average the rest metrics
            metrics_dict = {
                k: np.mean([x[k] for x in all_metrics_dict])
                for k in all_metrics_dict[0].keys()
            }

            # append the list
            loss_dict = {}
            for key in metrics_dict.keys():
                if key[:4] == "loss":
                    loss_dict[key] = metrics_dict[key]

            total_losses_reduced = sum(loss for loss in loss_dict.values())

            self.storage.put_scalar("total_loss", total_losses_reduced)
            if len(metrics_dict) > 1:
                self.storage.put_scalars(**metrics_dict)

    @torch.no_grad()
    def _update_teacher_model(self, keep_rate=0.9996):
        if comm.get_world_size() > 1:
            student_model_dict = {
                key[7:]: value for key, value in self.model.state_dict().items()
            }
        else:
            student_model_dict = self.model.state_dict()

        new_teacher_dict = OrderedDict()
        for key, value in self.model_teacher.state_dict().items():
            if key in student_model_dict.keys():
                new_teacher_dict[key] = (
                    student_model_dict[key] *
                    (1 - keep_rate) + value * keep_rate
                )
            else:
                raise Exception("{} is not found in student model".format(key))

        self.model_teacher.load_state_dict(new_teacher_dict)

    @torch.no_grad()
    def _copy_main_model(self):
        # initialize all parameters
        if comm.get_world_size() > 1:
            rename_model_dict = {
                key[7:]: value for key, value in self.model.state_dict().items()
            }
            self.model_teacher.load_state_dict(rename_model_dict)
        else:
            self.model_teacher.load_state_dict(self.model.state_dict())

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        return build_detection_test_loader(cfg, dataset_name)

    def build_hooks(self):
        cfg = self.cfg.clone()
        cfg.defrost()
        cfg.DATALOADER.NUM_WORKERS = 0  # save some memory and time for PreciseBN

        ret = [
            hooks.IterationTimer(),
            hooks.LRScheduler(self.optimizer, self.scheduler),
            hooks.PreciseBN(
                # Run at the same freq as (but before) evaluation.
                cfg.TEST.EVAL_PERIOD,
                self.model,
                # Build a new data loader to not affect training
                self.build_train_loader(cfg),
                cfg.TEST.PRECISE_BN.NUM_ITER,
            )
            if cfg.TEST.PRECISE_BN.ENABLED and get_bn_modules(self.model)
            else None,
        ]

        # Do PreciseBN before checkpointer, because it updates the model and need to
        # be saved by checkpointer.
        # This is not always the best: if checkpointing has a different frequency,
        # some checkpoints may have more precise statistics than others.
        if comm.is_main_process():
            ret.append(
                hooks.PeriodicCheckpointer(
                    self.checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD
                )
            )

        def test_and_save_results_student():
            self._last_eval_results_student = self.test(self.cfg, self.model)
            _last_eval_results_student = {
                k + "_student": self._last_eval_results_student[k]
                for k in self._last_eval_results_student.keys()
            }
            return _last_eval_results_student

        def test_and_save_results_teacher():
            self._last_eval_results_teacher = self.test(
                self.cfg, self.model_teacher)
            return self._last_eval_results_teacher

        # Uncomment the following line to enable evaluation on the student model
        # ret.append(hooks.EvalHook(cfg.TEST.EVAL_PERIOD,
        #            test_and_save_results_student))
        ret.append(hooks.EvalHook(cfg.TEST.EVAL_PERIOD,
                   test_and_save_results_teacher))

        if comm.is_main_process():
            # run writers in the end, so that evaluation metrics are written
            ret.append(hooks.PeriodicWriter(self.build_writers(), period=20))
        return ret

    def _get_detector_input_hook(self, module, input, output):
        self.student_align_feat[self.branch] = input[1][self.cfg.MODEL.RPN.IN_FEATURES[0]]

    def _register_input_hook_feat_align(self, model, target_layer):
        for (name, module) in model.named_modules():
            if name == target_layer:
                module.register_forward_hook(self._get_detector_input_hook)
        return True

    # ---- ETJC (Expert-Teacher Joint Consolidating, paper Sec. 4.3) ----

    def _get_prototype_feats_hook(self, module, input, output):
        # input = (images, features, gt_instances, ...) of the proposal generator
        self._proto_feats[self.branch] = input[1]

    def _register_input_hook_prototypes(self, model, target_layer):
        for (name, module) in model.named_modules():
            if name == target_layer:
                module.register_forward_hook(self._get_prototype_feats_hook)
        return True

    def _prototype_project(self, model, feats_dict, boxes_list):
        """ROI-pool boxes on captured backbone features and map them to the
        prototype space: P(R(F(X), B)) in Eq. (9)."""
        roi = model.roi_heads
        feats = [feats_dict[f] for f in roi.box_in_features]
        box_feats = roi.box_pooler(feats, boxes_list)
        box_feats = roi.box_head(box_feats)
        return model.prototype_head(box_feats)

    @staticmethod
    def _instance_score_field(inst):
        if inst.has("gt_scores"):
            return inst.gt_scores
        if inst.has("scores"):
            return inst.scores
        return inst.gt_boxes.tensor.new_ones(len(inst))

    def _prototype_zero_loss(self):
        """Zero loss connected to the student prototype network so its
        parameters always receive (zero) gradients, keeping DDP in sync."""
        student = self.model_student_ref
        return sum(p.sum() for p in student.prototype_head.parameters()) * 0.0

    def _etjc_losses(self, source_data, target_instances, teacher_dets, expert_labels):
        """
        Update the prototype banks and compute the alignment losses of Eq. (11)-(13).
        source_data: batched source inputs with gt 'instances'
        target_instances: pseudo-label Instances matching the 'supervised_target' batch
        teacher_dets: teacher detections on weak target images (or None)
        expert_labels: expert (VFM) pseudo-label Instances on weak target images (or None)
        """
        semisup = self.cfg.SEMISUPNET
        num_classes = self.cfg.MODEL.ROI_HEADS.NUM_CLASSES
        student = self.model_student_ref
        device = torch.device(student.device)
        losses = {}

        # Teacher target prototypes and (until frozen) expert target prototypes,
        # both in the teacher's EMA feature space, without gradient.
        if "unsup_data_weak" in self._proto_feats:
            with torch.no_grad():
                teacher_feats_dict = self._proto_feats["unsup_data_weak"]
                if teacher_dets is not None and sum(len(x) for x in teacher_dets):
                    feats = self._prototype_project(
                        self.model_teacher, teacher_feats_dict, [x.pred_boxes for x in teacher_dets]
                    )
                    self.proto_banks["teacher_tgt"].update(
                        feats,
                        torch.cat([x.scores for x in teacher_dets]),
                        torch.cat([x.pred_classes for x in teacher_dets]),
                    )
                if (
                    expert_labels is not None
                    and not self.proto_banks["expert_tgt"].frozen
                    and sum(len(x) for x in expert_labels)
                ):
                    feats = self._prototype_project(
                        self.model_teacher, teacher_feats_dict, [x.pred_boxes for x in expert_labels]
                    )
                    self.proto_banks["expert_tgt"].update(
                        feats,
                        torch.cat([x.scores for x in expert_labels]),
                        torch.cat([x.pred_classes for x in expert_labels]),
                    )
        # Freeze expert prototypes as the fixed alignment target once warmed up.
        if (
            self.iter >= semisup.ETJC_EXPERT_FREEZE_ITER
            and self.proto_banks["expert_tgt"].valid_mask().any()
        ):
            self.proto_banks["expert_tgt"].freeze()

        align_active = self.iter >= semisup.ETJC_START_ITER

        # Student target prototypes from the current batch (with gradient).
        protos_tgt = None
        if (
            target_instances is not None
            and "supervised_target" in self._proto_feats
            and sum(len(x) for x in target_instances)
        ):
            feats_t = self._prototype_project(
                student, self._proto_feats["supervised_target"], [x.gt_boxes for x in target_instances]
            )
            scores_t = torch.cat([self._instance_score_field(x) for x in target_instances]).to(device)
            classes_t = torch.cat([x.gt_classes for x in target_instances]).to(device)
            protos_tgt, conf_tgt = batch_class_prototypes(feats_t, scores_t, classes_t, num_classes)
            self.proto_banks["student_tgt"].update(feats_t, scores_t, classes_t)
            if align_active:
                valid_tgt = conf_tgt > 0
                expert_bank = self.proto_banks["expert_tgt"]
                loss_es = prototype_alignment_loss(
                    protos_tgt, valid_tgt, expert_bank.prototypes, expert_bank.valid_mask()
                )
                if loss_es is not None:
                    losses["loss_proto_es"] = loss_es
                teacher_bank = self.proto_banks["teacher_tgt"]
                loss_ts = prototype_alignment_loss(
                    protos_tgt, valid_tgt, teacher_bank.prototypes, teacher_bank.valid_mask()
                )
                if loss_ts is not None:
                    losses["loss_proto_ts"] = loss_ts

        # Student source prototypes from the current batch (with gradient).
        if source_data is not None and "supervised" in self._proto_feats:
            # Positions in boxes_list must match the captured feature batch, so
            # only proceed when every source image carries gt instances.
            if all("instances" in x for x in source_data):
                source_instances = [x["instances"].to(device) for x in source_data]
            else:
                source_instances = []
            if sum(len(x) for x in source_instances):
                feats_s = self._prototype_project(
                    student, self._proto_feats["supervised"], [x.gt_boxes for x in source_instances]
                )
                scores_s = torch.cat(
                    [x.gt_boxes.tensor.new_ones(len(x)) for x in source_instances]
                )
                classes_s = torch.cat([x.gt_classes for x in source_instances])
                protos_src, conf_src = batch_class_prototypes(feats_s, scores_s, classes_s, num_classes)
                self.proto_banks["student_src"].update(feats_s, scores_s, classes_s)
                if align_active:
                    valid_src = conf_src > 0
                    # Cross-domain alignment (Eq. 13), symmetric against EMA banks.
                    cd_terms = []
                    tgt_bank = self.proto_banks["student_tgt"]
                    loss_cd_s = prototype_alignment_loss(
                        protos_src, valid_src, tgt_bank.prototypes, tgt_bank.valid_mask()
                    )
                    if loss_cd_s is not None:
                        cd_terms.append(loss_cd_s)
                    if protos_tgt is not None:
                        src_bank = self.proto_banks["student_src"]
                        loss_cd_t = prototype_alignment_loss(
                            protos_tgt, conf_tgt > 0, src_bank.prototypes, src_bank.valid_mask()
                        )
                        if loss_cd_t is not None:
                            cd_terms.append(loss_cd_t)
                    if cd_terms:
                        losses["loss_proto_cd"] = sum(cd_terms) / len(cd_terms)
        return losses
