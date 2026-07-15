from dataclasses import dataclass
from typing import Optional

import torch

try:
    from detectron2.structures import Boxes, Instances, pairwise_iou
except ImportError:  # Allows pure fusion tests on machines without Detectron2.
    Boxes = None
    Instances = None
    pairwise_iou = None


@dataclass
class FusedDetection:
    box: torch.Tensor
    hard_class: torch.Tensor
    score: torch.Tensor
    quality: torch.Tensor
    soft_probs: Optional[torch.Tensor]


def _normalize_probs(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    probs = probs.float()
    denom = probs.sum(dim=-1, keepdim=True).clamp(min=eps)
    return probs / denom


def pad_class_probs(probs: torch.Tensor, width: int) -> torch.Tensor:
    """Pad the last probability dimension without changing scores or dtype."""
    if probs.ndim == 0:
        raise ValueError("class probabilities must have at least one dimension")
    if width < probs.shape[-1]:
        raise ValueError(
            "cannot pad class probabilities from width {} to {}".format(
                probs.shape[-1], width
            )
        )
    if width == probs.shape[-1]:
        return probs
    shape = list(probs.shape)
    shape[-1] = width
    padded = probs.new_zeros(shape)
    padded[..., : probs.shape[-1]] = probs
    return padded


def align_class_prob_widths(
    expert_probs: torch.Tensor,
    teacher_probs: torch.Tensor,
    num_classes: Optional[int] = None,
):
    width = max(num_classes or 0, expert_probs.shape[-1], teacher_probs.shape[-1])
    return pad_class_probs(expert_probs, width), pad_class_probs(teacher_probs, width)


def fill_unassessed_quality(
    quality: torch.Tensor, assessed_indices: torch.Tensor
) -> torch.Tensor:
    """Fill unassessed boxes with the mean assessed quality for the same image."""
    if quality.ndim != 1:
        raise ValueError("box quality must be a one-dimensional tensor")
    if quality.numel() == 0 or assessed_indices.numel() == 0:
        return quality
    assessed_indices = assessed_indices.to(device=quality.device, dtype=torch.long)
    if assessed_indices.min() < 0 or assessed_indices.max() >= quality.numel():
        raise IndexError("assessed quality index is out of range")
    filled = quality.clone()
    assessed_mask = torch.zeros_like(filled, dtype=torch.bool)
    assessed_mask[assessed_indices] = True
    filled[~assessed_mask] = filled[assessed_mask].mean()
    return filled


def _fusion_weight(score: torch.Tensor, quality: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    score = score.float().clamp(min=1e-6)
    quality = quality.float().clamp(min=1e-6)
    return score.pow(alpha) * quality.pow(beta)


def fuse_matched_pair(
    expert_box: torch.Tensor,
    teacher_box: torch.Tensor,
    expert_probs: torch.Tensor,
    teacher_probs: torch.Tensor,
    expert_quality: torch.Tensor,
    teacher_quality: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    use_soft_label: bool = True,
    class_mode: str = "soft",
    class_discrepancy_eps: float = 0.15,
    expert_score: Optional[torch.Tensor] = None,
    expert_cls: Optional[torch.Tensor] = None,
    teacher_score: Optional[torch.Tensor] = None,
    teacher_cls: Optional[torch.Tensor] = None,
) -> FusedDetection:
    if class_mode not in {"soft", "epsilon"}:
        raise ValueError("class_mode must be 'soft' or 'epsilon'")
    device = teacher_box.device
    expert_box = expert_box.to(device)
    teacher_box = teacher_box.to(device)
    expert_probs = expert_probs.to(device)
    teacher_probs = teacher_probs.to(device)
    expert_quality = expert_quality.to(device)
    teacher_quality = teacher_quality.to(device)
    expert_probs, teacher_probs = align_class_prob_widths(
        expert_probs, teacher_probs
    )
    # Hard class and confidence come from the detector's assigned class/score
    # when supplied. For a full class posterior, argmax(class_probs) can differ
    # from the box's assigned class, so relying on it would corrupt stage-1
    # (consistent/inconsistent split, fusion weight). They fall back to
    # argmax(raw probs) for the legacy one-hot*score inputs, where the two
    # coincide. class_probs is used only for the soft-label blend below.
    raw_e_score, raw_e_cls = expert_probs.float().max(dim=-1)
    raw_t_score, raw_t_cls = teacher_probs.float().max(dim=-1)
    expert_score = raw_e_score if expert_score is None else expert_score.to(device).float()
    expert_cls = raw_e_cls if expert_cls is None else expert_cls.to(device).long()
    teacher_score = raw_t_score if teacher_score is None else teacher_score.to(device).float()
    teacher_cls = raw_t_cls if teacher_cls is None else teacher_cls.to(device).long()
    expert_probs = _normalize_probs(expert_probs)
    teacher_probs = _normalize_probs(teacher_probs)

    expert_weight = _fusion_weight(expert_score, expert_quality, alpha, beta)
    teacher_weight = _fusion_weight(teacher_score, teacher_quality, alpha, beta)
    denom = (expert_weight + teacher_weight).clamp(min=1e-6)

    fused_box = (expert_weight * expert_box.float() + teacher_weight * teacher_box.float()) / denom
    fused_probs = _normalize_probs(expert_weight * expert_probs + teacher_weight * teacher_probs)
    # Fused confidence is the weighted mean of the two assigned confidences, so
    # it stays comparable with the unilateral thresholds.
    fused_score = (expert_weight * expert_score + teacher_weight * teacher_score) / denom
    fused_quality = (expert_quality.float() * expert_weight + teacher_quality.float() * teacher_weight) / denom

    is_inconsistent = expert_cls != teacher_cls
    if not is_inconsistent:
        # Stage 1: both models agree on the class; keep the fused box, hard label.
        fused_cls = expert_cls
        soft_probs = None
    elif class_mode == "epsilon":
        # Paper Eq. (6): follow the teacher only when its confidence exceeds the
        # expert's by the discrepancy threshold epsilon, otherwise use the expert.
        if (teacher_score - expert_score).item() >= class_discrepancy_eps:
            fused_cls, fused_score = teacher_cls, teacher_score
        else:
            fused_cls, fused_score = expert_cls, expert_score
        soft_probs = None
    else:
        # Stage 2: inconsistent class -> soft label from the blended posteriors.
        fused_cls = fused_probs.max(dim=-1).indices
        soft_probs = fused_probs if use_soft_label else None
    return FusedDetection(
        box=fused_box,
        hard_class=fused_cls.long(),
        score=fused_score,
        quality=fused_quality,
        soft_probs=soft_probs,
    )


def _instance_probs(instances: Instances) -> torch.Tensor:
    if instances.has("class_probs"):
        return instances.class_probs
    if instances.has("gt_soft_classes"):
        return instances.gt_soft_classes

    classes = instances.pred_classes if instances.has("pred_classes") else instances.gt_classes
    scores = instances.scores if instances.has("scores") else instances.gt_scores
    num_classes = int(classes.max().item()) + 1 if len(classes) else 0
    probs = scores.new_zeros((len(classes), num_classes))
    if len(classes):
        probs[torch.arange(len(classes), device=classes.device), classes] = scores
    return probs


def _instance_boxes(instances: Instances) -> torch.Tensor:
    if instances.has("pred_boxes"):
        return instances.pred_boxes.tensor
    return instances.gt_boxes.tensor


def _instance_scores(instances: Instances) -> torch.Tensor:
    if instances.has("scores"):
        return instances.scores
    if instances.has("gt_scores"):
        return instances.gt_scores
    return _instance_probs(instances).max(dim=1).values


def _instance_classes(instances: Instances) -> torch.Tensor:
    if instances.has("pred_classes"):
        return instances.pred_classes
    return instances.gt_classes


def _instance_quality(instances: Instances) -> torch.Tensor:
    if instances.has("box_quality"):
        return instances.box_quality
    if instances.has("gt_quality"):
        return instances.gt_quality
    return _instance_scores(instances).new_ones(len(instances))


def build_collaborative_pseudo_labels(
    expert: Instances,
    teacher: Instances,
    iou_threshold: float = 0.5,
    base_threshold: float = 0.8,
    teacher_unilateral_threshold: float = 1.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    soft_inconsistent: bool = True,
    class_mode: str = "soft",
    class_discrepancy_eps: float = 0.15,
    num_classes: Optional[int] = None,
    matched_score_threshold: float = 0.0,
) -> Instances:
    if Boxes is None or Instances is None or pairwise_iou is None:
        raise ImportError("Detectron2 is required to build collaborative pseudo labels.")

    image_shape = expert.image_size
    expert_boxes = _instance_boxes(expert)
    teacher_boxes = _instance_boxes(teacher)
    device = teacher_boxes.device if len(teacher) else expert_boxes.device
    output = Instances(image_shape)

    if len(expert) == 0 and len(teacher) == 0:
        output.gt_boxes = Boxes(torch.empty((0, 4), device=device))
        output.gt_classes = torch.empty((0,), dtype=torch.long, device=device)
        output.gt_scores = torch.empty((0,), device=device)
        output.gt_quality = torch.empty((0,), device=device)
        output.gt_is_soft = torch.empty((0,), dtype=torch.bool, device=device)
        output.gt_soft_classes = torch.empty((0, num_classes or 0), device=device)
        return output

    expert_boxes = expert_boxes.to(device)
    teacher_boxes = teacher_boxes.to(device)
    expert_probs = _instance_probs(expert).to(device)
    teacher_probs = _instance_probs(teacher).to(device)
    expert_probs, teacher_probs = align_class_prob_widths(
        expert_probs, teacher_probs, num_classes=num_classes
    )
    soft_width = expert_probs.shape[1]
    expert_scores = _instance_scores(expert).to(device)
    teacher_scores = _instance_scores(teacher).to(device)
    expert_classes = _instance_classes(expert).to(device)
    teacher_classes = _instance_classes(teacher).to(device)
    expert_quality = _instance_quality(expert).to(device)
    teacher_quality = _instance_quality(teacher).to(device)

    matched_expert = set()
    matched_teacher = set()
    fused = []
    if len(expert) and len(teacher):
        ious = pairwise_iou(Boxes(expert_boxes), Boxes(teacher_boxes))
        candidates = torch.nonzero(ious >= iou_threshold, as_tuple=False)
        if len(candidates):
            order = torch.argsort(ious[candidates[:, 0], candidates[:, 1]], descending=True)
            for idx in order.tolist():
                expert_idx = int(candidates[idx, 0].item())
                teacher_idx = int(candidates[idx, 1].item())
                if expert_idx in matched_expert or teacher_idx in matched_teacher:
                    continue
                fused_det = fuse_matched_pair(
                    expert_boxes[expert_idx],
                    teacher_boxes[teacher_idx],
                    expert_probs[expert_idx],
                    teacher_probs[teacher_idx],
                    expert_quality[expert_idx],
                    teacher_quality[teacher_idx],
                    alpha=alpha,
                    beta=beta,
                    use_soft_label=soft_inconsistent,
                    class_mode=class_mode,
                    class_discrepancy_eps=class_discrepancy_eps,
                    expert_score=expert_scores[expert_idx],
                    expert_cls=expert_classes[expert_idx],
                    teacher_score=teacher_scores[teacher_idx],
                    teacher_cls=teacher_classes[teacher_idx],
                )
                # Cross-model agreement lowers the confidence bar relative to
                # the unilateral thresholds, but matched pairs of two weak
                # detections must still be rejected.
                if fused_det.score.item() >= matched_score_threshold:
                    fused.append(fused_det)
                    matched_expert.add(expert_idx)
                    matched_teacher.add(teacher_idx)

    boxes = [item.box for item in fused]
    classes = [item.hard_class for item in fused]
    scores = [item.score for item in fused]
    qualities = [item.quality for item in fused]
    is_soft = [torch.tensor(item.soft_probs is not None, device=device) for item in fused]
    soft_probs = [item.soft_probs for item in fused]

    for idx in range(len(expert)):
        if idx in matched_expert or expert_scores[idx] < base_threshold:
            continue
        boxes.append(expert_boxes[idx])
        classes.append(expert_classes[idx])
        scores.append(expert_scores[idx])
        qualities.append(expert_quality[idx])
        is_soft.append(torch.tensor(False, device=device))
        soft_probs.append(None)

    teacher_unilateral_disabled = teacher_unilateral_threshold >= 1.0
    for idx in range(len(teacher)):
        if (
            idx in matched_teacher
            or teacher_unilateral_disabled
            or teacher_scores[idx] < teacher_unilateral_threshold
        ):
            continue
        boxes.append(teacher_boxes[idx])
        classes.append(teacher_classes[idx])
        scores.append(teacher_scores[idx])
        qualities.append(teacher_quality[idx])
        is_soft.append(torch.tensor(False, device=device))
        soft_probs.append(None)

    if boxes:
        output.gt_boxes = Boxes(torch.stack(boxes))
        output.gt_classes = torch.stack(classes).long()
        output.gt_scores = torch.stack(scores)
        output.gt_quality = torch.stack(qualities)
        output.gt_is_soft = torch.stack(is_soft).bool()
        dense_probs = output.gt_scores.new_zeros((len(boxes), soft_width))
        for idx, prob in enumerate(soft_probs):
            if prob is None:
                dense_probs[idx, output.gt_classes[idx]] = output.gt_scores[idx]
            else:
                dense_probs[idx, : prob.numel()] = prob
        output.gt_soft_classes = _normalize_probs(dense_probs)
    else:
        output.gt_boxes = Boxes(torch.empty((0, 4), device=device))
        output.gt_classes = torch.empty((0,), dtype=torch.long, device=device)
        output.gt_scores = torch.empty((0,), device=device)
        output.gt_quality = torch.empty((0,), device=device)
        output.gt_is_soft = torch.empty((0,), dtype=torch.bool, device=device)
        output.gt_soft_classes = torch.empty((0, soft_width), device=device)
    return output
