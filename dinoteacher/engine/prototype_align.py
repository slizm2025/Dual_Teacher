"""
Expert-Teacher Joint Consolidating (ETJC) module from
"Expert-Teacher-Student Collaborative Learning for Domain Adaptive Object
Detection" (CVPR 2026), Sec. 4.3.

Implements:
- A lightweight 2-layer MLP prototype network attached to ROI features (Eq. 9).
- Confidence-weighted mini-batch prototypes (Eq. 9) and confidence-weighted
  EMA prototype banks (Eq. 10).
- Cosine prototype alignment losses over valid classes (Eq. 11-13), used for
  expert-student, teacher-student, and cross-domain (source-target) alignment.

This file only depends on torch so the math can be unit-tested without
Detectron2.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeNetwork(nn.Module):
    """2-layer MLP mapping ROI features to d-dimensional prototype space (Eq. 9)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = torch.flatten(x, start_dim=1)
        return self.mlp(x)


def batch_class_prototypes(
    features: torch.Tensor,
    scores: torch.Tensor,
    classes: torch.Tensor,
    num_classes: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Confidence-weighted per-class mini-batch prototypes (Eq. 9).

    Args:
        features: (N, d) prototype-space features of N detections.
        scores: (N,) confidence scores s_{k,n}.
        classes: (N,) predicted/assigned class indices in [0, num_classes).
    Returns:
        prototypes: (K, d) p_k^new, zeros for classes absent from the batch.
        confidence: (K,) aggregated confidence s_k = sum_n s_{k,n}.
    """
    d = features.shape[1] if features.dim() == 2 else 0
    prototypes = features.new_zeros((num_classes, d))
    confidence = features.new_zeros((num_classes,))
    if len(features) == 0:
        return prototypes, confidence
    scores = scores.float().clamp(min=0.0)
    valid = (classes >= 0) & (classes < num_classes)
    if not valid.any():
        return prototypes, confidence
    features = features[valid]
    scores = scores[valid]
    classes = classes[valid].long()
    prototypes.index_add_(0, classes, features * scores.unsqueeze(1))
    confidence.index_add_(0, classes, scores)
    denom = confidence.clamp(min=1e-12).unsqueeze(1)
    prototypes = prototypes / denom
    return prototypes, confidence


class PrototypeBank:
    """
    Confidence-weighted EMA prototype bank (Eq. 10):
        p_{t+1} = (a' m_t p_t + s_k p_new) / (a' m_t + s_k)
        m_{t+1} = a' m_t + s_k
    Kept outside of the model state dict on purpose: the trainer EMA-copies
    model weights from student to teacher, which must not overwrite banks.
    """

    def __init__(self, num_classes: int, dim: int, momentum: float = 0.999, device=None):
        self.num_classes = num_classes
        self.dim = dim
        self.momentum = momentum
        self.prototypes = torch.zeros((num_classes, dim), device=device)
        self.confidence = torch.zeros((num_classes,), device=device)
        self.frozen = False

    def to(self, device):
        self.prototypes = self.prototypes.to(device)
        self.confidence = self.confidence.to(device)
        return self

    @torch.no_grad()
    def update(self, features: torch.Tensor, scores: torch.Tensor, classes: torch.Tensor):
        if self.frozen or len(features) == 0:
            return
        self.prototypes = self.prototypes.to(features.device)
        self.confidence = self.confidence.to(features.device)
        new_protos, new_conf = batch_class_prototypes(
            features.detach(), scores.detach(), classes.detach(), self.num_classes
        )
        seen = new_conf > 0
        if not seen.any():
            return
        old_weight = self.momentum * self.confidence[seen]
        denom = (old_weight + new_conf[seen]).clamp(min=1e-12)
        self.prototypes[seen] = (
            old_weight.unsqueeze(1) * self.prototypes[seen]
            + new_conf[seen].unsqueeze(1) * new_protos[seen]
        ) / denom.unsqueeze(1)
        self.confidence[seen] = self.momentum * self.confidence[seen] + new_conf[seen]

    def freeze(self):
        self.frozen = True

    def valid_mask(self) -> torch.Tensor:
        return self.confidence > 0

    def state_dict(self) -> dict:
        return {
            "prototypes": self.prototypes,
            "confidence": self.confidence,
            "frozen": self.frozen,
        }

    def load_state_dict(self, state: dict):
        self.prototypes = state["prototypes"].to(self.prototypes.device)
        self.confidence = state["confidence"].to(self.confidence.device)
        self.frozen = bool(state.get("frozen", False))


def prototype_alignment_loss(
    prototypes_a: torch.Tensor,
    valid_a: torch.Tensor,
    prototypes_b: torch.Tensor,
    valid_b: torch.Tensor,
) -> Optional[torch.Tensor]:
    """
    Cosine prototype alignment (Eq. 11-13):
        L = 1/|V| * sum_{k in V} (1 - cos(p_a_k, p_b_k)),
    where V is the set of classes valid on both sides. Returns None when V is
    empty so callers can skip the loss for this step.
    """
    valid = valid_a & valid_b
    if not valid.any():
        return None
    a = prototypes_a[valid]
    b = prototypes_b[valid]
    cos = F.cosine_similarity(a, b, dim=1, eps=1e-8)
    return (1.0 - cos).mean()
