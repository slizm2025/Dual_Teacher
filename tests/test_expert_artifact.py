import pytest
import torch

from dinoteacher.engine.expert_artifact import (
    ExpertConfigSummary,
    PrototypeBanksCheckpoint,
    build_artifact,
    diff_artifact_reference,
    validate_artifact_structure,
)
from dinoteacher.engine.prototype_align import PrototypeBank


def test_artifact_structure_passes_and_records_metadata():
    bank = PrototypeBank(8, 128, 0.999)
    bank.update(torch.ones(1, 128), torch.tensor([0.8]), torch.tensor([0]))
    config = ExpertConfigSummary("build_dino_vit_backbone", 8, "dinov3_vith16plus", 128)

    artifact = build_artifact(
        bank, "BDD_day_train", 20000, "model_0019999.pth", 0.8, config
    )

    validate_artifact_structure(artifact, num_classes=8, prototype_dim=128)
    assert artifact.frozen is True
    assert artifact.config == config


def test_artifact_structure_rejects_shape_mismatch():
    bank = PrototypeBank(8, 128, 0.999)
    config = ExpertConfigSummary("build_dino_vit_backbone", 8, "dinov3_vith16plus", 128)
    artifact = build_artifact(bank, "BDD_day_train", 20000, "model.pth", 0.8, config)

    # Different NUM_CLASSES / dim is a structural error (bank cannot align).
    with pytest.raises(ValueError, match="structure mismatch"):
        validate_artifact_structure(artifact, num_classes=7, prototype_dim=128)


def test_iteration_and_dataset_are_reported_not_rejected():
    bank = PrototypeBank(8, 128, 0.999)
    config = ExpertConfigSummary("build_dino_vit_backbone", 8, "dinov3_vith16plus", 128)
    # A non-20k checkpoint no longer raises: it is diagnosed.
    artifact = build_artifact(bank, "BDD_day_train", 40000, "model_final.pth", 0.8, config)

    validate_artifact_structure(artifact, num_classes=8, prototype_dim=128)  # ok
    diffs = diff_artifact_reference(artifact, dataset="BDD_day_train", iteration=20000)
    assert any(field == "checkpoint_iteration" for field, _, _ in diffs)


def test_prototype_banks_round_trip_checkpoint_state():
    source = {"student_tgt": PrototypeBank(2, 3, 0.9)}
    source["student_tgt"].update(
        torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([0.75]), torch.tensor([1])
    )
    state = PrototypeBanksCheckpoint(source).state_dict()
    restored = {"student_tgt": PrototypeBank(2, 3, 0.9)}

    PrototypeBanksCheckpoint(restored).load_state_dict(state)

    torch.testing.assert_close(
        restored["student_tgt"].prototypes, source["student_tgt"].prototypes
    )
    torch.testing.assert_close(
        restored["student_tgt"].confidence, source["student_tgt"].confidence
    )



def test_prototype_banks_round_trip_checkpoint_state():
    source = {"student_tgt": PrototypeBank(2, 3, 0.9)}
    source["student_tgt"].update(
        torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([0.75]), torch.tensor([1])
    )
    state = PrototypeBanksCheckpoint(source).state_dict()
    restored = {"student_tgt": PrototypeBank(2, 3, 0.9)}

    PrototypeBanksCheckpoint(restored).load_state_dict(state)

    torch.testing.assert_close(
        restored["student_tgt"].prototypes, source["student_tgt"].prototypes
    )
    torch.testing.assert_close(
        restored["student_tgt"].confidence, source["student_tgt"].confidence
    )
