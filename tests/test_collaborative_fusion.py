import torch

from dinoteacher.engine.collaborative_fusion import (
    fill_unassessed_quality,
    fuse_matched_pair,
)


def test_quality_aware_box_fusion_prefers_higher_quality_box():
    expert_box = torch.tensor([0.0, 0.0, 10.0, 10.0])
    teacher_box = torch.tensor([2.0, 0.0, 12.0, 10.0])
    expert_probs = torch.tensor([0.9, 0.1])
    teacher_probs = torch.tensor([0.9, 0.1])

    fused = fuse_matched_pair(
        expert_box,
        teacher_box,
        expert_probs,
        teacher_probs,
        expert_quality=torch.tensor(0.9),
        teacher_quality=torch.tensor(0.3),
    )

    assert fused.box[0].item() < 1.0
    assert fused.box[2].item() < 11.0


def test_inconsistent_pair_keeps_soft_label_distribution():
    expert_box = torch.tensor([0.0, 0.0, 10.0, 10.0])
    teacher_box = torch.tensor([0.0, 0.0, 10.0, 10.0])
    expert_probs = torch.tensor([0.8, 0.2])
    teacher_probs = torch.tensor([0.25, 0.75])

    fused = fuse_matched_pair(
        expert_box,
        teacher_box,
        expert_probs,
        teacher_probs,
        expert_quality=torch.tensor(0.5),
        teacher_quality=torch.tensor(0.5),
    )

    assert fused.soft_probs is not None
    assert torch.allclose(fused.soft_probs.sum(), torch.tensor(1.0))
    assert 0.45 < fused.soft_probs[0].item() < 0.60
    assert 0.40 < fused.soft_probs[1].item() < 0.55


def test_epsilon_mode_follows_teacher_only_above_discrepancy_threshold():
    expert_box = torch.tensor([0.0, 0.0, 10.0, 10.0])
    teacher_box = torch.tensor([0.0, 0.0, 10.0, 10.0])
    quality = torch.tensor(1.0)

    # teacher_score - expert_score = 0.95 - 0.7 = 0.25 >= eps -> teacher class
    fused = fuse_matched_pair(
        expert_box,
        teacher_box,
        expert_probs=torch.tensor([0.7, 0.3]),
        teacher_probs=torch.tensor([0.05, 0.95]),
        expert_quality=quality,
        teacher_quality=quality,
        class_mode="epsilon",
        class_discrepancy_eps=0.15,
    )
    assert fused.hard_class.item() == 1
    assert fused.soft_probs is None

    # teacher_score - expert_score = 0.75 - 0.7 = 0.05 < eps -> expert class
    fused = fuse_matched_pair(
        expert_box,
        teacher_box,
        expert_probs=torch.tensor([0.7, 0.3]),
        teacher_probs=torch.tensor([0.25, 0.75]),
        expert_quality=quality,
        teacher_quality=quality,
        class_mode="epsilon",
        class_discrepancy_eps=0.15,
    )
    assert fused.hard_class.item() == 0
    assert fused.soft_probs is None


def test_one_hot_score_rows_keep_real_confidence():
    # The trainer stores class_probs as one-hot * score. Normalizing first
    # would collapse both confidences to 1.0 and disable the confidence term:
    # the fusion must read the RAW scores (0.9 vs 0.3) instead.
    expert_box = torch.tensor([0.0, 0.0, 10.0, 10.0])
    teacher_box = torch.tensor([4.0, 0.0, 14.0, 10.0])
    quality = torch.tensor(1.0)

    fused = fuse_matched_pair(
        expert_box,
        teacher_box,
        expert_probs=torch.tensor([0.9, 0.0]),  # one-hot * 0.9
        teacher_probs=torch.tensor([0.3, 0.0]),  # one-hot * 0.3
        expert_quality=quality,
        teacher_quality=quality,
    )

    # weights 0.9 vs 0.3 -> x0 = 4 * 0.3 / 1.2 = 1.0 (confidence-only midpoint
    # would be 2.0, degenerate weighting would also give 2.0)
    assert abs(fused.box[0].item() - 1.0) < 1e-4
    # fused score is the weighted mean of raw confidences, not a constant 1.0
    expected_score = (0.9 * 0.9 + 0.3 * 0.3) / 1.2
    assert abs(fused.score.item() - expected_score) < 1e-4


def test_fusion_pads_mismatched_probability_widths():
    fused = fuse_matched_pair(
        expert_box=torch.tensor([0.0, 0.0, 10.0, 10.0]),
        teacher_box=torch.tensor([0.0, 0.0, 10.0, 10.0]),
        expert_probs=torch.tensor([0.9, 0.0, 0.0]),
        teacher_probs=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8]),
        expert_quality=torch.tensor(1.0),
        teacher_quality=torch.tensor(1.0),
    )

    assert fused.soft_probs is not None
    assert fused.soft_probs.shape == (8,)
    assert torch.allclose(fused.soft_probs.sum(), torch.tensor(1.0))


def test_unassessed_quality_uses_assessed_mean():
    quality = torch.tensor([0.2, 0.8, 1.0, 1.0])
    filled = fill_unassessed_quality(quality, torch.tensor([0, 1]))

    assert torch.allclose(filled, torch.tensor([0.2, 0.8, 0.5, 0.5]))
