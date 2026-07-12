import pytest
import torch

from dinoteacher.engine.expert_artifact import (
    ExpertConfigSummary,
    PrototypeBanksCheckpoint,
    build_artifact,
    validate_artifact,
)
from dinoteacher.engine.prototype_align import PrototypeBank


def test_artifact_is_frozen_and_records_reproducibility_metadata():
    bank = PrototypeBank(8, 128, 0.999)
    bank.update(torch.ones(1, 128), torch.tensor([0.8]), torch.tensor([0]))
    config = ExpertConfigSummary("build_dino_vit_backbone", 8, "dinov3_vith16plus", 128)

    artifact = build_artifact(
        bank, "BDD_day_train", 20000, "model_0019999.pth", 0.8, config
    )

    validate_artifact(artifact, "BDD_day_train", 20000, 8, 128)
    assert artifact.frozen is True
    assert artifact.config == config


def test_artifact_rejects_the_40k_checkpoint_for_prototypes():
    bank = PrototypeBank(8, 128, 0.999)
    config = ExpertConfigSummary("build_dino_vit_backbone", 8, "dinov3_vith16plus", 128)
    artifact = build_artifact(bank, "BDD_day_train", 40000, "model_final.pth", 0.8, config)

    with pytest.raises(ValueError, match="20000"):
        validate_artifact(artifact, "BDD_day_train", 20000, 8, 128)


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
