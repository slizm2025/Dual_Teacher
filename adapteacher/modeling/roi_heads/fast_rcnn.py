# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.modeling.roi_heads.fast_rcnn import (
    FastRCNNOutputLayers,
    # FastRCNNOutputs,
)

"""
This is removed from the newer versions of detectron2, we add it back for compatibility.
We don't use focal loss in our code, but it is in the code for Adaptive Teacher.
"""
from fvcore.nn import giou_loss, smooth_l1_loss
from detectron2.layers import batched_nms, cat, cross_entropy, nonzero_tuple
from detectron2.structures import Boxes, Instances
from detectron2.utils.events import get_event_storage

def _log_classification_stats(pred_logits, gt_classes, prefix="fast_rcnn"):
    """
    Log the classification metrics to EventStorage.

    Args:
        pred_logits: Rx(K+1) logits. The last column is for background class.
        gt_classes: R labels
    """
    num_instances = gt_classes.numel()

    if num_instances == 0:
        return

    pred_classes = pred_logits.argmax(dim=1)
    bg_class_ind = pred_logits.shape[1] - 1

    fg_inds = (gt_classes >= 0) & (gt_classes < bg_class_ind)
    num_fg = fg_inds.nonzero().numel()
    fg_gt_classes = gt_classes[fg_inds]
    fg_pred_classes = pred_classes[fg_inds]

    num_false_negative = (fg_pred_classes == bg_class_ind).nonzero().numel()
    num_accurate = (pred_classes == gt_classes).nonzero().numel()
    fg_num_accurate = (fg_pred_classes == fg_gt_classes).nonzero().numel()

    storage = get_event_storage()
    storage.put_scalar(f"{prefix}/cls_accuracy", num_accurate / num_instances)

    if num_fg > 0:
        storage.put_scalar(f"{prefix}/fg_cls_accuracy", fg_num_accurate / num_fg)
        storage.put_scalar(f"{prefix}/false_negative", num_false_negative / num_fg)

class FastRCNNOutputs:
    """
    An internal implementation that stores information about outputs of a Fast R-CNN head,
    and provides methods that are used to decode the outputs of a Fast R-CNN head.
    """

    def __init__(
        self,
        box2box_transform,
        pred_class_logits,
        pred_proposal_deltas,
        proposals,
        smooth_l1_beta=0.0,
        box_reg_loss_type="smooth_l1",
    ):
        """
        Args:
            box2box_transform (Box2BoxTransform/Box2BoxTransformRotated):
                box2box transform instance for proposal-to-detection transformations.
            pred_class_logits (Tensor): A tensor of shape (R, K + 1) storing the predicted class
                logits for all R predicted object instances.
                Each row corresponds to a predicted object instance.
            pred_proposal_deltas (Tensor): A tensor of shape (R, K * B) or (R, B) for
                class-specific or class-agnostic regression. It stores the predicted deltas that
                transform proposals into final box detections.
                B is the box dimension (4 or 5).
                When B is 4, each row is [dx, dy, dw, dh (, ....)].
                When B is 5, each row is [dx, dy, dw, dh, da (, ....)].
            proposals (list[Instances]): A list of N Instances, where Instances i stores the
                proposals for image i, in the field "proposal_boxes".
                When training, each Instances must have ground-truth labels
                stored in the field "gt_classes" and "gt_boxes".
                The total number of all instances must be equal to R.
            smooth_l1_beta (float): The transition point between L1 and L2 loss in
                the smooth L1 loss function. When set to 0, the loss becomes L1. When
                set to +inf, the loss becomes constant 0.
            box_reg_loss_type (str): Box regression loss type. One of: "smooth_l1", "giou"
        """
        self.box2box_transform = box2box_transform
        self.num_preds_per_image = [len(p) for p in proposals]
        self.pred_class_logits = pred_class_logits
        self.pred_proposal_deltas = pred_proposal_deltas
        self.smooth_l1_beta = smooth_l1_beta
        self.box_reg_loss_type = box_reg_loss_type

        self.image_shapes = [x.image_size for x in proposals]

        if len(proposals):
            box_type = type(proposals[0].proposal_boxes)
            # cat(..., dim=0) concatenates over all images in the batch
            self.proposals = box_type.cat([p.proposal_boxes for p in proposals])
            assert (
                not self.proposals.tensor.requires_grad
            ), "Proposals should not require gradients!"

            # "gt_classes" exists if and only if training. But other gt fields may
            # not necessarily exist in training for images that have no groundtruth.
            if proposals[0].has("gt_classes"):
                self.gt_classes = cat([p.gt_classes for p in proposals], dim=0)
                # Soft pseudo-label fields can be missing for images without any
                # pseudo boxes (label_and_sample_proposals only copies gt_ fields
                # when the image has ground truth), so gather them per image with
                # hard-label fallbacks instead of trusting proposals[0].
                soft_widths = [
                    p.gt_soft_classes.shape[1] for p in proposals if p.has("gt_soft_classes")
                ]
                if soft_widths:
                    width = max(soft_widths)
                    soft_list = []
                    is_soft_list = []
                    for p in proposals:
                        if p.has("gt_soft_classes"):
                            soft = p.gt_soft_classes
                            if soft.shape[1] < width:
                                padded = soft.new_zeros((soft.shape[0], width))
                                padded[:, : soft.shape[1]] = soft
                                soft = padded
                        else:
                            soft = self.pred_class_logits.new_zeros((len(p), width))
                        soft_list.append(soft)
                        if p.has("gt_is_soft"):
                            is_soft_list.append(p.gt_is_soft.bool())
                        else:
                            is_soft_list.append(
                                torch.zeros(len(p), dtype=torch.bool, device=self.gt_classes.device)
                            )
                    self.gt_soft_classes = cat(soft_list, dim=0)
                    self.gt_is_soft = cat(is_soft_list, dim=0)
                else:
                    self.gt_soft_classes = None
                    self.gt_is_soft = None

                # If "gt_boxes" does not exist, the proposals must be all negative and
                # should not be included in regression loss computation.
                # Here we just use proposal_boxes as an arbitrary placeholder because its
                # value won't be used in self.box_reg_loss().
                gt_boxes = [
                    p.gt_boxes if p.has("gt_boxes") else p.proposal_boxes for p in proposals
                ]
                self.gt_boxes = box_type.cat(gt_boxes)
        else:
            self.proposals = Boxes(torch.zeros(0, 4, device=self.pred_proposal_deltas.device))
        self._no_instances = len(self.proposals) == 0  # no instances found

    def softmax_cross_entropy_loss(self):
        """
        Deprecated
        """
        _log_classification_stats(self.pred_class_logits, self.gt_classes)
        bg_class_ind = self.pred_class_logits.shape[1] - 1
        if self.gt_soft_classes is not None and self.gt_is_soft is not None:
            soft_fg_mask = self.gt_is_soft & (self.gt_classes >= 0) & (self.gt_classes < bg_class_ind)
        else:
            soft_fg_mask = None
        if self.gt_soft_classes is not None and self.gt_is_soft is not None and soft_fg_mask.any():
            loss = self.pred_class_logits.sum() * 0.0
            hard_mask = ~soft_fg_mask
            if hard_mask.any():
                loss = loss + cross_entropy(
                    self.pred_class_logits[hard_mask],
                    self.gt_classes[hard_mask],
                    reduction="sum",
                )
            soft_mask = soft_fg_mask
            if soft_mask.any():
                soft_targets = self.gt_soft_classes[soft_mask].to(self.pred_class_logits.device)
                num_logits = self.pred_class_logits.shape[1]
                if soft_targets.shape[1] < num_logits:
                    padded = soft_targets.new_zeros((soft_targets.shape[0], num_logits))
                    padded[:, : soft_targets.shape[1]] = soft_targets
                    soft_targets = padded
                elif soft_targets.shape[1] > num_logits:
                    soft_targets = soft_targets[:, :num_logits]
                soft_targets = soft_targets / soft_targets.sum(dim=1, keepdim=True).clamp(min=1e-12)
                log_probs = F.log_softmax(self.pred_class_logits[soft_mask], dim=1)
                loss = loss + (-(soft_targets * log_probs).sum(dim=1)).sum()
            return loss / max(self.gt_classes.numel(), 1)
        return cross_entropy(self.pred_class_logits, self.gt_classes, reduction="mean")

    def box_reg_loss(self):
        """
        Deprecated
        """
        if self._no_instances:
            return 0.0 * self.pred_proposal_deltas.sum()

        box_dim = self.proposals.tensor.size(1)  # 4 or 5
        cls_agnostic_bbox_reg = self.pred_proposal_deltas.size(1) == box_dim
        device = self.pred_proposal_deltas.device

        bg_class_ind = self.pred_class_logits.shape[1] - 1
        # Box delta loss is only computed between the prediction for the gt class k
        # (if 0 <= k < bg_class_ind) and the target; there is no loss defined on predictions
        # for non-gt classes and background.
        # Empty fg_inds should produce a valid loss of zero because reduction=sum.
        fg_inds = nonzero_tuple((self.gt_classes >= 0) & (self.gt_classes < bg_class_ind))[0]

        if cls_agnostic_bbox_reg:
            # pred_proposal_deltas only corresponds to foreground class for agnostic
            gt_class_cols = torch.arange(box_dim, device=device)
        else:
            # pred_proposal_deltas for class k are located in columns [b * k : b * k + b],
            # where b is the dimension of box representation (4 or 5)
            # Note that compared to Detectron1,
            # we do not perform bounding box regression for background classes.
            gt_class_cols = box_dim * self.gt_classes[fg_inds, None] + torch.arange(
                box_dim, device=device
            )

        if self.box_reg_loss_type == "smooth_l1":
            gt_proposal_deltas = self.box2box_transform.get_deltas(
                self.proposals.tensor, self.gt_boxes.tensor
            )
            loss_box_reg = smooth_l1_loss(
                self.pred_proposal_deltas[fg_inds[:, None], gt_class_cols],
                gt_proposal_deltas[fg_inds],
                self.smooth_l1_beta,
                reduction="sum",
            )
        elif self.box_reg_loss_type == "giou":
            fg_pred_boxes = self.box2box_transform.apply_deltas(
                self.pred_proposal_deltas[fg_inds[:, None], gt_class_cols],
                self.proposals.tensor[fg_inds],
            )
            loss_box_reg = giou_loss(
                fg_pred_boxes,
                self.gt_boxes.tensor[fg_inds],
                reduction="sum",
            )
        else:
            raise ValueError(f"Invalid bbox reg loss type '{self.box_reg_loss_type}'")

        loss_box_reg = loss_box_reg / self.gt_classes.numel()
        return loss_box_reg

    def losses(self):
        """
        Deprecated
        """
        return {"loss_cls": self.softmax_cross_entropy_loss(), "loss_box_reg": self.box_reg_loss()}

    def predict_boxes(self):
        """
        Deprecated
        """
        pred = self.box2box_transform.apply_deltas(self.pred_proposal_deltas, self.proposals.tensor)
        return pred.split(self.num_preds_per_image, dim=0)

    def predict_probs(self):
        """
        Deprecated
        """
        probs = F.softmax(self.pred_class_logits, dim=-1)
        return probs.split(self.num_preds_per_image, dim=0)


class FastRCNNSoftLabelOutputLayers(FastRCNNOutputLayers):
    """
    Cross-entropy FastRCNN output layers extended for collaborative pseudo
    labels: proposals matched to fused expert/teacher boxes with inconsistent
    classes carry a soft class distribution (gt_soft_classes, gt_is_soft) and
    are trained with soft-label cross-entropy; everything else (source ground
    truth, consistent or unilateral pseudo boxes) falls back to the standard
    hard-label cross-entropy.
    """

    def losses(self, predictions, proposals):
        scores, proposal_deltas = predictions
        outputs = FastRCNNOutputs(
            self.box2box_transform,
            scores,
            proposal_deltas,
            proposals,
            self.smooth_l1_beta,
            self.box_reg_loss_type,
        )
        losses = outputs.losses()
        loss_weight = getattr(self, "loss_weight", {})
        return {k: v * loss_weight.get(k, 1.0) for k, v in losses.items()}

    def inference(self, predictions, proposals):
        """Standard Fast R-CNN inference that additionally attaches the full
        foreground class posterior of each kept box as ``class_probs`` [R, C].

        The base implementation discards the softmax distribution after NMS,
        keeping only the top-1 score. Collaborative pseudo-label fusion uses the
        full posterior to build richer soft labels for matched-but-inconsistent
        detections; stage-1 (box fusion) and stage-3 (thresholding) still read
        the ``scores``/``pred_classes`` fields, so they are unaffected.
        """
        boxes = self.predict_boxes(predictions, proposals)
        scores = self.predict_probs(predictions, proposals)
        image_shapes = [x.image_size for x in proposals]
        results = [
            self._inference_single_image_with_probs(boxes_i, scores_i, shape_i)
            for boxes_i, scores_i, shape_i in zip(boxes, scores, image_shapes)
        ]
        # The base ROI head unpacks (instances, kept_indices) and drops the
        # second element; the full posterior already rides on the instances.
        return results, None

    def _inference_single_image_with_probs(self, boxes, scores, image_shape):
        valid_mask = torch.isfinite(boxes).all(dim=1) & torch.isfinite(scores).all(dim=1)
        if not valid_mask.all():
            boxes = boxes[valid_mask]
            scores = scores[valid_mask]
        # Drop the background column; foreground posterior width == num_classes.
        fg_probs = scores[:, :-1]
        num_bbox_reg_classes = boxes.shape[1] // 4
        boxes = Boxes(boxes.reshape(-1, 4))
        boxes.clip(image_shape)
        boxes = boxes.tensor.view(-1, num_bbox_reg_classes, 4)

        filter_mask = fg_probs > self.test_score_thresh
        filter_inds = filter_mask.nonzero()
        if num_bbox_reg_classes == 1:
            boxes = boxes[filter_inds[:, 0], 0]
        else:
            boxes = boxes[filter_mask]
        kept_scores = fg_probs[filter_mask]

        keep = batched_nms(boxes, kept_scores, filter_inds[:, 1], self.test_nms_thresh)
        if self.test_topk_per_image >= 0:
            keep = keep[: self.test_topk_per_image]
        boxes, kept_scores, filter_inds = boxes[keep], kept_scores[keep], filter_inds[keep]

        result = Instances(image_shape)
        result.pred_boxes = Boxes(boxes)
        result.scores = kept_scores
        result.pred_classes = filter_inds[:, 1]
        # Full foreground posterior of each kept box's proposal row [R, C].
        result.class_probs = fg_probs[filter_inds[:, 0]]
        return result


# focal loss
class FastRCNNFocaltLossOutputLayers(FastRCNNOutputLayers):
    def __init__(self, cfg, input_shape):
        super(FastRCNNFocaltLossOutputLayers, self).__init__(cfg, input_shape)
        self.num_classes = cfg.MODEL.ROI_HEADS.NUM_CLASSES

    def losses(self, predictions, proposals):
        """
        Args:
            predictions: return values of :meth:`forward()`.
            proposals (list[Instances]): proposals that match the features
                that were used to compute predictions.
        """
        scores, proposal_deltas = predictions
        losses = FastRCNNFocalLoss(
            self.box2box_transform,
            scores,
            proposal_deltas,
            proposals,
            self.smooth_l1_beta,
            self.box_reg_loss_type,
            num_classes=self.num_classes,
        ).losses()

        return losses


class FastRCNNFocalLoss(FastRCNNOutputs):
    """
    A class that stores information about outputs of a Fast R-CNN head.
    It provides methods that are used to decode the outputs of a Fast R-CNN head.
    """

    def __init__(
        self,
        box2box_transform,
        pred_class_logits,
        pred_proposal_deltas,
        proposals,
        smooth_l1_beta=0.0,
        box_reg_loss_type="smooth_l1",
        num_classes=80,
    ):
        super(FastRCNNFocalLoss, self).__init__(
            box2box_transform,
            pred_class_logits,
            pred_proposal_deltas,
            proposals,
            smooth_l1_beta,
            box_reg_loss_type,
        )
        self.num_classes = num_classes

    def losses(self):
        return {
            "loss_cls": self.comput_focal_loss(),
            "loss_box_reg": self.box_reg_loss(),
        }

    def comput_focal_loss(self):
        if self._no_instances:
            return 0.0 * self.pred_class_logits.sum()
        else:
            FC_loss = FocalLoss(
                gamma=1.5,
                num_classes=self.num_classes,
            )
            total_loss = FC_loss(input=self.pred_class_logits, target=self.gt_classes)
            total_loss = total_loss / self.gt_classes.shape[0]

            return total_loss


class FocalLoss(nn.Module):
    def __init__(
        self,
        weight=None,
        gamma=1.0,
        num_classes=80,
    ):
        super(FocalLoss, self).__init__()
        assert gamma >= 0
        self.gamma = gamma
        self.weight = weight

        self.num_classes = num_classes

    def forward(self, input, target):
        # focal loss
        CE = F.cross_entropy(input, target, reduction="none")
        p = torch.exp(-CE)
        loss = (1 - p) ** self.gamma * CE
        return loss.sum()
