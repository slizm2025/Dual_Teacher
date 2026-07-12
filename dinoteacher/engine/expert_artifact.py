from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from dinoteacher.engine.prototype_align import PrototypeBank


ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class ExpertConfigSummary:
    backbone_name: str
    num_classes: int
    dino_model: str
    prototype_dim: int


@dataclass
class ExpertPrototypeArtifact:
    prototypes: torch.Tensor
    confidence: torch.Tensor
    frozen: bool
    num_classes: int
    prototype_dim: int
    momentum: float
    dataset: str
    checkpoint_iteration: int
    checkpoint_path: str
    confidence_threshold: float
    config: ExpertConfigSummary
    artifact_version: int = ARTIFACT_VERSION


def build_artifact(bank, dataset, checkpoint_iteration, checkpoint_path, threshold, config):
    bank.freeze()
    return ExpertPrototypeArtifact(
        prototypes=bank.prototypes.detach().cpu(),
        confidence=bank.confidence.detach().cpu(),
        frozen=True,
        num_classes=bank.num_classes,
        prototype_dim=bank.dim,
        momentum=bank.momentum,
        dataset=dataset,
        checkpoint_iteration=checkpoint_iteration,
        checkpoint_path=str(checkpoint_path),
        confidence_threshold=float(threshold),
        config=config,
    )


def save_artifact(artifact, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = asdict(artifact)
    torch.save(state, str(path))


def load_artifact(path, map_location="cpu"):
    state = torch.load(path, map_location=map_location)
    if not isinstance(state, dict):
        raise ValueError("expert prototype artifact must contain a dictionary")
    config = state.get("config")
    if not isinstance(config, dict):
        raise ValueError("expert prototype artifact is missing typed config metadata")
    state["config"] = ExpertConfigSummary(**config)
    return ExpertPrototypeArtifact(**state)


def validate_artifact(artifact, dataset, iteration, num_classes, prototype_dim):
    expected = {
        "artifact_version": ARTIFACT_VERSION,
        "dataset": dataset,
        "checkpoint_iteration": iteration,
        "num_classes": num_classes,
        "prototype_dim": prototype_dim,
        "frozen": True,
    }
    errors = []
    for field, expected_value in expected.items():
        actual = getattr(artifact, field)
        if actual != expected_value:
            errors.append("{}={!r} (expected {!r})".format(field, actual, expected_value))
    if artifact.prototypes.shape != (num_classes, prototype_dim):
        errors.append("invalid prototype shape {}".format(tuple(artifact.prototypes.shape)))
    if artifact.confidence.shape != (num_classes,):
        errors.append("invalid confidence shape {}".format(tuple(artifact.confidence.shape)))
    if errors:
        raise ValueError("expert prototype artifact mismatch: " + "; ".join(errors))


def artifact_bank(artifact, device):
    bank = PrototypeBank(
        artifact.num_classes, artifact.prototype_dim, artifact.momentum, device
    )
    bank.load_state_dict(
        {
            "prototypes": artifact.prototypes,
            "confidence": artifact.confidence,
            "frozen": True,
        }
    )
    return bank


class PrototypeBanksCheckpoint:
    def __init__(self, banks):
        self.banks = banks

    def state_dict(self):
        return {name: bank.state_dict() for name, bank in self.banks.items()}

    def load_state_dict(self, state):
        missing = set(self.banks) - set(state)
        if missing:
            raise ValueError("checkpoint missing prototype banks: {}".format(sorted(missing)))
        for name, bank in self.banks.items():
            bank.load_state_dict(state[name])
