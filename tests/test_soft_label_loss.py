"""
Tests that the ROI classification loss actually consumes the soft labels
produced by the collaborative fusion (requires Detectron2; skipped where it is
not installed).
"""

import math

import pytest
import torch

detectron2 = pytest.importorskip("detectron2")
from detectron2.modeling.box_regression import Box2BoxTransform  # noqa: E402
from detectron2.structures import Boxes, Instances  # noqa: E402
from detectron2.utils.events import EventStorage  # noqa: E402

from adapteacher.modeling.roi_heads.fast_rcnn import FastRCNNOutputs  # noqa: E402


IMAGE_SIZE = (100, 100)
NUM_CLASSES = 2  # foreground classes; logits have NUM_CLASSES + 1 columns


def make_proposals(gt_classes, soft=None, is_soft=None):
    n = len(gt_classes)
    inst = Instances(IMAGE_SIZE)
    boxes = torch.arange(n, dtype=torch.float32).unsqueeze(1) * 10.0
    boxes = torch.cat([boxes, boxes, boxes + 5.0, boxes + 5.0], dim=1)
    inst.proposal_boxes = Boxes(boxes)
    inst.gt_boxes = Boxes(boxes.clone())
    inst.gt_classes = torch.tensor(gt_classes, dtype=torch.long)
    if soft is not None:
        inst.gt_soft_classes = torch.tensor(soft, dtype=torch.float32)
        inst.gt_is_soft = torch.tensor(is_soft, dtype=torch.bool)
    return inst


def build_outputs(proposals, logits):
    n = sum(len(p) for p in proposals)
    deltas = torch.zeros((n, 4))
    return FastRCNNOutputs(
        Box2BoxTransform(weights=(10.0, 10.0, 5.0, 5.0)),
        logits,
        deltas,
        proposals,
    )


def test_soft_proposals_use_soft_cross_entropy():
    # one soft foreground proposal with distribution [0.5, 0.5, 0.0]
    proposals = [
        make_proposals([0], soft=[[0.5, 0.5]], is_soft=[True]),
    ]
    logits = torch.tensor([[2.0, 0.0, -1.0]])

    with EventStorage(0):
        loss = build_outputs(proposals, logits).softmax_cross_entropy_loss()

    log_probs = torch.log_softmax(logits, dim=1)[0]
    # soft targets padded with 0 background probability
    expected = -(0.5 * log_probs[0] + 0.5 * log_probs[1])
    assert math.isclose(loss.item(), expected.item(), rel_tol=1e-5)


def test_hard_proposals_fall_back_to_plain_cross_entropy():
    proposals = [make_proposals([1])]
    logits = torch.tensor([[0.1, 3.0, -0.5]])

    with EventStorage(0):
        loss = build_outputs(proposals, logits).softmax_cross_entropy_loss()

    expected = torch.nn.functional.cross_entropy(logits, torch.tensor([1]))
    assert math.isclose(loss.item(), expected.item(), rel_tol=1e-5)


def test_mixed_batch_where_one_image_lacks_soft_fields():
    # Image A carries soft fields, image B (e.g. no pseudo boxes at matching
    # time) does not: the loss must not crash and B must be treated as hard.
    img_a = make_proposals([0], soft=[[0.5, 0.5]], is_soft=[True])
    img_b = make_proposals([1])
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.1, 3.0, -0.5]])

    with EventStorage(0):
        loss = build_outputs([img_a, img_b], logits).softmax_cross_entropy_loss()

    log_probs = torch.log_softmax(logits, dim=1)
    soft_term = -(0.5 * log_probs[0, 0] + 0.5 * log_probs[0, 1])
    hard_term = torch.nn.functional.cross_entropy(
        logits[1:2], torch.tensor([1]), reduction="sum"
    )
    expected = (soft_term + hard_term) / 2.0
    assert math.isclose(loss.item(), expected.item(), rel_tol=1e-5)
