"""
End-to-end tests for the three collaborative-fusion behaviours (requires
Detectron2; skipped automatically where it is not installed):

1. matched + consistent class  -> box fusion weighted by confidence AND quality
2. matched + inconsistent class -> soft label kept for supervision
3. unilateral detections        -> plain confidence filtering per side
"""

import pytest
import torch

detectron2 = pytest.importorskip("detectron2")
from detectron2.structures import Boxes, Instances  # noqa: E402

from dinoteacher.engine.collaborative_fusion import build_collaborative_pseudo_labels  # noqa: E402


IMAGE_SIZE = (100, 100)


def make_instances(boxes, probs, quality=None):
    inst = Instances(IMAGE_SIZE)
    boxes = torch.tensor(boxes, dtype=torch.float32)
    probs = torch.tensor(probs, dtype=torch.float32)
    inst.pred_boxes = Boxes(boxes)
    inst.class_probs = probs
    inst.scores = probs.max(dim=1).values if len(probs) else torch.zeros((0,))
    inst.pred_classes = probs.argmax(dim=1) if len(probs) else torch.zeros((0,), dtype=torch.long)
    if quality is not None:
        inst.box_quality = torch.tensor(quality, dtype=torch.float32)
    return inst


def test_consistent_pair_uses_quality_in_box_fusion():
    # Same class on both sides, same confidence, but expert has much higher
    # localization quality -> fused box must sit closer to the expert box.
    expert = make_instances([[0.0, 0.0, 10.0, 10.0]], [[0.9, 0.1]], quality=[0.9])
    teacher = make_instances([[4.0, 0.0, 14.0, 10.0]], [[0.9, 0.1]], quality=[0.3])

    out = build_collaborative_pseudo_labels(expert, teacher, num_classes=2)

    assert len(out) == 1
    x0 = out.gt_boxes.tensor[0, 0].item()
    # Confidence-only fusion would give the midpoint (2.0); quality weighting
    # (0.9 vs 0.3) must pull it to 4 * 0.3/1.2 = 1.0.
    assert abs(x0 - 1.0) < 1e-4
    assert not out.gt_is_soft[0]


def test_inconsistent_pair_kept_as_soft_label():
    expert = make_instances([[0.0, 0.0, 10.0, 10.0]], [[0.85, 0.15]], quality=[1.0])
    teacher = make_instances([[0.0, 0.0, 10.0, 10.0]], [[0.2, 0.8]], quality=[1.0])

    out = build_collaborative_pseudo_labels(expert, teacher, num_classes=2)

    assert len(out) == 1
    assert bool(out.gt_is_soft[0])
    soft = out.gt_soft_classes[0]
    assert soft.shape[0] == 2
    assert torch.allclose(soft.sum(), torch.tensor(1.0))
    assert soft.min() > 0.0  # both classes keep probability mass


def test_unilateral_detections_filtered_by_confidence():
    # Expert-only boxes: kept above base threshold, dropped below.
    expert = make_instances(
        [[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]],
        [[0.9, 0.1], [0.6, 0.4]],
    )
    teacher = make_instances(
        [[80.0, 80.0, 90.0, 90.0]],
        [[0.99, 0.01]],
    )

    out = build_collaborative_pseudo_labels(
        expert,
        teacher,
        base_threshold=0.8,
        teacher_unilateral_threshold=0.95,
        num_classes=2,
    )

    # expert box 1 (0.9 > 0.8) kept, expert box 2 (0.6) dropped,
    # teacher box (0.99 >= 0.95) kept
    assert len(out) == 2
    assert not out.gt_is_soft.any()
    kept_x0 = sorted(out.gt_boxes.tensor[:, 0].tolist())
    assert kept_x0 == [0.0, 80.0]

    # With the strict default threshold (1.0) the teacher-only box is dropped.
    out_strict = build_collaborative_pseudo_labels(
        expert, teacher, base_threshold=0.8, teacher_unilateral_threshold=1.0, num_classes=2
    )
    assert len(out_strict) == 1
    assert out_strict.gt_boxes.tensor[0, 0].item() == 0.0


def test_matched_low_confidence_pair_rejected():
    # Two weak detections agreeing on the same background clutter must not
    # become a pseudo label, while a strong agreeing pair passes the (lower)
    # matched threshold even though the teacher side is below BBOX_THRESHOLD.
    expert = make_instances(
        [[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]],
        [[0.2, 0.0], [0.85, 0.0]],  # one-hot * score rows, as in the trainer
        quality=[1.0, 1.0],
    )
    teacher = make_instances(
        [[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]],
        [[0.25, 0.0], [0.6, 0.0]],
        quality=[1.0, 1.0],
    )

    out = build_collaborative_pseudo_labels(
        expert,
        teacher,
        base_threshold=0.8,
        matched_score_threshold=0.5,
        num_classes=2,
    )

    # weak pair (0.2 / 0.25) rejected; strong pair (0.85 / 0.6 -> fused ~0.75) kept
    assert len(out) == 1
    assert out.gt_boxes.tensor[0, 0].item() == 50.0
    assert out.gt_scores[0].item() > 0.5


def test_soft_width_consistent_for_empty_images():
    empty = make_instances([], torch.zeros((0, 2)))
    out = build_collaborative_pseudo_labels(empty, empty, num_classes=8)
    assert out.gt_soft_classes.shape == (0, 8)


def test_mismatched_probability_widths_are_padded_before_fusion():
    expert = make_instances(
        [[0.0, 0.0, 10.0, 10.0]],
        [[0.9, 0.0, 0.0]],
        quality=[1.0],
    )
    teacher = make_instances(
        [[0.0, 0.0, 10.0, 10.0]],
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8]],
        quality=[1.0],
    )

    out = build_collaborative_pseudo_labels(expert, teacher, num_classes=8)

    assert len(out) == 1
    assert out.gt_soft_classes.shape == (1, 8)
    assert bool(out.gt_is_soft[0])


def test_rejected_match_allows_strong_expert_unilateral_fallback():
    expert = make_instances(
        [[0.0, 0.0, 10.0, 10.0]],
        [[0.9, 0.0]],
        quality=[0.05],
    )
    teacher = make_instances(
        [[0.0, 0.0, 10.0, 10.0]],
        [[0.2, 0.0]],
        quality=[1.0],
    )

    out = build_collaborative_pseudo_labels(
        expert,
        teacher,
        base_threshold=0.8,
        teacher_unilateral_threshold=1.0,
        matched_score_threshold=0.5,
        num_classes=2,
    )

    assert len(out) == 1
    assert torch.allclose(out.gt_scores, torch.tensor([0.9]))
    assert torch.allclose(out.gt_boxes.tensor, expert.pred_boxes.tensor)


def test_unilateral_thresholds_include_exact_boundary_on_both_sides():
    expert = make_instances([[0.0, 0.0, 10.0, 10.0]], [[0.8, 0.0]])
    teacher = make_instances([[50.0, 50.0, 60.0, 60.0]], [[0.95, 0.0]])

    out = build_collaborative_pseudo_labels(
        expert,
        teacher,
        base_threshold=0.8,
        teacher_unilateral_threshold=0.95,
        num_classes=2,
    )

    assert len(out) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_mixed_device_inputs_are_aligned_to_teacher_device():
    expert = make_instances([[0.0, 0.0, 10.0, 10.0]], [[0.9, 0.1]])
    teacher = make_instances([[0.0, 0.0, 10.0, 10.0]], [[0.8, 0.2]]).to("cuda")

    out = build_collaborative_pseudo_labels(expert, teacher, num_classes=2)

    assert out.gt_boxes.tensor.device.type == "cuda"
    assert out.gt_soft_classes.device.type == "cuda"


def test_teacher_threshold_one_disables_even_exact_score():
    expert = make_instances([], torch.zeros((0, 2)))
    teacher = make_instances([[0.0, 0.0, 10.0, 10.0]], [[1.0, 0.0]])

    out = build_collaborative_pseudo_labels(
        expert, teacher, teacher_unilateral_threshold=1.0, num_classes=2
    )

    assert len(out) == 0
