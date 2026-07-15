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


def validate_artifact_structure(artifact, num_classes, prototype_dim):
    """Structural checks that must pass for the bank to load and align: schema
    version and the class/dimension shapes (compared against the model's actual
    NUM_CLASSES / ETJC_PROTO_DIM). Raises on mismatch."""
    errors = []
    if artifact.artifact_version != ARTIFACT_VERSION:
        errors.append(
            "artifact_version={!r} (incompatible with {!r})".format(
                artifact.artifact_version, ARTIFACT_VERSION
            )
        )
    if artifact.num_classes != num_classes:
        errors.append("num_classes={!r} (model expects {!r})".format(artifact.num_classes, num_classes))
    if artifact.prototype_dim != prototype_dim:
        errors.append(
            "prototype_dim={!r} (model expects {!r})".format(artifact.prototype_dim, prototype_dim)
        )
    if artifact.prototypes.shape != (num_classes, prototype_dim):
        errors.append("invalid prototype shape {}".format(tuple(artifact.prototypes.shape)))
    if artifact.confidence.shape != (num_classes,):
        errors.append("invalid confidence shape {}".format(tuple(artifact.confidence.shape)))
    if errors:
        raise ValueError("expert prototype artifact structure mismatch: " + "; ".join(errors))


def diff_artifact_reference(artifact, dataset, iteration):
    """Diagnostic comparison against the official-default dataset/iteration and
    the expected frozen state. Returns [(field, actual, expected), ...]; the
    caller reports these, they do not block."""
    reference = {"dataset": dataset, "checkpoint_iteration": iteration, "frozen": True}
    return [
        (field, getattr(artifact, field), expected)
        for field, expected in reference.items()
        if getattr(artifact, field) != expected
    ]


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
